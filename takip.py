#!/usr/bin/env python3
"""
Gelişmiş Çizgi Takip Sistemi (takip.py)
--------------------------------------
Özellikler:
1. Görüntü & Işık Dayanıklılığı: HSV parlama (glare) maskeleme + inpaint,
   adaptif LUT gamma düzeltme, hızlı aydınlatma bölme (shadow flattening)
   ve yatay MORPH_BLACKHAT + adaptiveThreshold füzyonu.
2. CLAHE: Kuş bakışı (BEV) alanında yerel kontrast eşitleme.
3. ROI Önceliği: Kalman tahminine göre daralan/genişleyen dinamik arama penceresi.
4. Yanlış Hedef & Gölge Eleme: Alan, minAreaRect kalınlık/uzunluk, açı,
   solidity, parlama örtüşmesi ve iki taraflı omuz kontrastı (bilateral contrast).
5. Çoklu Yatay Şerit (Multi-ROI): Yakından uzağa ağırlıklandırılmış 5 yatay şerit.
6. Kuş Bakışı Dönüşüm (BEV): Konveks dörtgen doğrulamalı perspektif dönüşüm
   ve ters projeksiyon (kamera görüntüsü üzerine geri çizim).
7. dt-uyumlu 4 durumlu Kalman Filtresi: [x_ref, vx, egim, v_egim], adaptif R,
   tek şeritte Joseph-formu 1B güncelleme, Mahalanobis kapılama ve sönümlü coasting.

Gereksinimler: Python 3.10+, OpenCV (cv2), NumPy.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence

import cv2
import numpy as np

LOGGER = logging.getLogger("takip")


class TakipDurumu(Enum):
    """Kalman izleyicisinin durum makinesi."""

    BASLATILIYOR = "INIT"
    TAKIPLENIYOR = "TRACKING"
    TAHMIN = "COASTING"
    KAYIP = "LOST"


@dataclass(frozen=True)
class SeritTanimi:
    """BEV koordinatlarında tek bir yatay analiz şeridi."""

    indeks: int
    y_bas: int
    y_bit: int
    agirlik: float

    @property
    def y_merkez(self) -> float:
        return 0.5 * (self.y_bas + self.y_bit)

    @property
    def yukseklik(self) -> int:
        return self.y_bit - self.y_bas


@dataclass
class KonturAdayi:
    """Doğrulanan veya elenen konturun ölçüm ve skor bilgileri."""

    serit_indeks: int
    kontur: np.ndarray
    cx_bev: float
    cy_bev: float
    alan: float
    genislik: float
    uzunluk: float
    aci_derece: float
    solidity: float
    omuz_kontrasti: float
    parlama_orani: float
    skor: float = 0.0
    kabul: bool = False
    elenme_nedeni: str = ""


@dataclass
class SeritSonucu:
    """Tek bir yatay şeridin işleme sonucu."""

    tanim: SeritTanimi
    roi_x0: int
    roi_x1: int
    genisletildi: bool
    en_iyi: Optional[KonturAdayi]
    adaylar: list[KonturAdayi] = field(default_factory=list)


@dataclass
class Olcum:
    """Çoklu şeritten birleştirilip Kalman filtresine verilen ölçüm."""

    gecerli: bool
    cx_ref: float = 0.0
    egim: Optional[float] = None
    egrilik: float = 0.0
    serit_sayisi: int = 0
    guven: float = 0.0


@dataclass
class TakipSonucu:
    """Her kare için döndürülen çıktı ve görselleştirme panelleri."""

    zaman: float
    durum: TakipDurumu
    sapma_px: float
    normalize_hata: float
    aci_derece: float
    egrilik: float
    guven: float
    aktif_serit: int
    toplam_serit: int
    roi_odak_orani: float
    parlama_orani: float
    islem_ms: float
    fps: float
    durum_std_px: float
    mahalanobis_d2: float
    olcum_reddedildi: bool
    sapma_metre: Optional[float]
    bev_maske: np.ndarray
    bev_gelismis: np.ndarray
    serit_sonuclari: list[SeritSonucu]
    gorsel_kamera: np.ndarray
    gorsel_bev: np.ndarray


@dataclass
class Ayarlar:
    """Tüm modüller için merkezi yapılandırma."""

    # Giriş çözünürlüğü
    kare_genislik: int = 640
    kare_yukseklik: int = 480

    # 6) Kuş Bakışı Dönüşüm (normalize [x, y], saat yönü: sol-üst -> sağ-üst -> sağ-alt -> sol-alt)
    bev_kaynak_norm: tuple[tuple[float, float], ...] = (
        (0.20, 0.44),
        (0.80, 0.44),
        (0.98, 0.98),
        (0.02, 0.98),
    )
    bev_genislik: int = 400
    bev_yukseklik: int = 480
    bev_kenar_payi: float = 0.10
    piksel_basi_metre: Optional[float] = None

    # 1) Işık, gölge ve parlama dayanıklılığı
    parlama_v_esik: int = 244
    parlama_s_esik: int = 42
    parlama_dilate_k: int = 7
    parlama_inpaint_r: int = 5
    parlama_maks_oran: float = 0.12
    aydinlatma_olcek: int = 4
    aydinlatma_sigma: float = 9.0
    gamma_hedef: float = 0.56
    gamma_min: float = 0.55
    gamma_maks: float = 2.20
    blackhat_genislik_orani: float = 0.28
    blackhat_min_esik: int = 18

    # 2) CLAHE
    clahe_clip: float = 2.2
    clahe_grid: tuple[int, int] = (8, 8)

    # Eşikleme ve morfoloji
    blur_k: int = 5
    adaptif_blok: int = 31
    adaptif_c: int = 8
    morph_open_k: int = 3
    morph_close_k: int = 7

    # 5) Çoklu Yatay Şerit (yakından uzağa öncelik ağırlıklı)
    serit_sayisi: int = 5
    serit_agirliklari: tuple[float, ...] = (1.00, 0.85, 0.70, 0.55, 0.40)

    # 3) Dinamik ROI önceliği
    roi_dar_yari: int = 80
    roi_orta_yari: int = 135
    roi_kilit_std_esik: float = 28.0
    roi_tam_tarama_yedek: bool = True

    # 4) Kontur doğrulama ve gölge eleme
    min_alan: float = 180.0
    maks_alan_orani: float = 0.32
    min_cizgi_kalinlik: float = 6.0
    maks_cizgi_kalinlik: float = 68.0
    min_uzunluk: float = 24.0
    min_solidity: float = 0.55
    maks_aci_derece: float = 65.0
    min_omuz_kontrasti: float = 14.0
    omuz_bosluk_px: int = 18
    omuz_ornekleme_px: int = 16
    maks_parlama_ortusme: float = 0.40
    nominal_kalinlik: float = 24.0
    maks_sicrama_px: float = 150.0

    # Kalman filtresi (4 durumlu, dt-uyumlu)
    kf_ivme_x: float = 14000.0
    kf_ivme_egim: float = 30.0
    kf_olcum_std_x: float = 4.0
    kf_olcum_std_egim: float = 0.06
    kf_kapi_2b: float = 9.21  # Ki-kare %99 (2 serbestlik derecesi)
    kf_kapi_1b: float = 6.63  # Ki-kare %99 (1 serbestlik derecesi)
    kf_maks_ardisik_red: int = 5
    kf_maks_tahmin_kare: int = 12
    kf_hiz_sonumleme: float = 0.88
    kf_min_dt: float = 1.0 / 240.0
    kf_maks_dt: float = 0.25

    # Görselleştirme
    redleri_goster: bool = False

    def __post_init__(self) -> None:
        if self.adaptif_blok % 2 == 0 or self.adaptif_blok < 3:
            raise ValueError("adaptif_blok 3 veya büyük tek sayı olmalıdır.")
        if self.blur_k % 2 == 0 or self.blur_k < 1:
            raise ValueError("blur_k 1 veya büyük tek sayı olmalıdır.")
        if self.serit_sayisi < 2 or len(self.serit_agirliklari) != self.serit_sayisi:
            raise ValueError("serit_agirliklari uzunluğu serit_sayisi ile eşleşmelidir.")


class KusBakisiDonusturucu:
    """Kuş bakışı (BEV) ileri/geri perspektif dönüşümü ve geçerli alan maskesi."""

    def __init__(self, ayar: Ayarlar) -> None:
        self.ayar = ayar
        w, h = ayar.kare_genislik, ayar.kare_yukseklik
        bw, bh = ayar.bev_genislik, ayar.bev_yukseklik

        self.kaynak_dortgen = np.array(
            [[px * w, py * h] for px, py in ayar.bev_kaynak_norm], dtype=np.float32
        )
        if not self._konveks_mi(self.kaynak_dortgen):
            raise ValueError("bev_kaynak_norm kesin konveks bir dörtgen oluşturmalıdır.")

        pay = ayar.bev_kenar_payi * bw
        self.hedef_dortgen = np.array(
            [[pay, 0.0], [bw - pay, 0.0], [bw - pay, float(bh - 1)], [pay, float(bh - 1)]],
            dtype=np.float32,
        )

        self.M = cv2.getPerspectiveTransform(self.kaynak_dortgen, self.hedef_dortgen)
        self.M_ters = cv2.getPerspectiveTransform(self.hedef_dortgen, self.kaynak_dortgen)

        xs, ys = self.kaynak_dortgen[:, 0], self.kaynak_dortgen[:, 1]
        self.kaynak_kutu = (
            max(0, int(math.floor(float(xs.min()))) - 4),
            max(0, int(math.floor(float(ys.min()))) - 4),
            min(w, int(math.ceil(float(xs.max()))) + 4),
            min(h, int(math.ceil(float(ys.max()))) + 4),
        )

        # Yamuk dışındaki siyah dolgu piksellerinin çizgi sanılmasını önler
        beyaz = np.full((h, w), 255, dtype=np.uint8)
        maske = cv2.warpPerspective(
            beyaz, self.M, (bw, bh), flags=cv2.INTER_NEAREST, borderValue=0
        )
        erode_k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        self.gecerli_maske = cv2.erode(maske, erode_k)

    @staticmethod
    def _konveks_mi(pts: np.ndarray) -> bool:
        if pts.shape != (4, 2):
            return False
        capraz = []
        for i in range(4):
            a = pts[(i + 1) % 4] - pts[i]
            b = pts[(i + 2) % 4] - pts[(i + 1) % 4]
            capraz.append(float(a[0] * b[1] - a[1] * b[0]))
        return all(c > 1e-3 for c in capraz) or all(c < -1e-3 for c in capraz)

    def bev_cevir(
        self,
        goruntu: np.ndarray,
        interpolasyon: int = cv2.INTER_LINEAR,
        sinir_modu: int = cv2.BORDER_REPLICATE,
    ) -> np.ndarray:
        return cv2.warpPerspective(
            goruntu,
            self.M,
            (self.ayar.bev_genislik, self.ayar.bev_yukseklik),
            flags=interpolasyon,
            borderMode=sinir_modu,
        )

    def kameraya_yansit(self, pts_bev: np.ndarray) -> np.ndarray:
        if pts_bev.size == 0:
            return pts_bev.reshape(0, 2)
        girdi = np.asarray(pts_bev, dtype=np.float32).reshape(-1, 1, 2)
        cikti = cv2.perspectiveTransform(girdi, self.M_ters)
        return cikti.reshape(-1, 2)


class IsikOnIsleyici:
    """Parlama giderme, gamma düzeltme, gölge bastırma ve CLAHE hattı."""

    def __init__(self, ayar: Ayarlar, bev: KusBakisiDonusturucu) -> None:
        self.ayar = ayar
        self.bev = bev
        self.clahe = cv2.createCLAHE(
            clipLimit=ayar.clahe_clip, tileGridSize=ayar.clahe_grid
        )
        self._parlama_k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (ayar.parlama_dilate_k, ayar.parlama_dilate_k)
        )
        bh_w = max(25, int(round(ayar.bev_genislik * ayar.blackhat_genislik_orani)))
        if bh_w % 2 == 0:
            bh_w += 1
        self._blackhat_k = cv2.getStructuringElement(cv2.MORPH_RECT, (bh_w, 1))
        self._open_k = cv2.getStructuringElement(
            cv2.MORPH_RECT, (ayar.morph_open_k, ayar.morph_open_k)
        )
        self._close_k = cv2.getStructuringElement(
            cv2.MORPH_RECT, (ayar.morph_close_k, ayar.morph_close_k)
        )

    def _parlama_bastir(self, bgr_kirpma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hsv = cv2.cvtColor(bgr_kirpma, cv2.COLOR_BGR2HSV)
        maske = (hsv[:, :, 2] >= self.ayar.parlama_v_esik) & (
            hsv[:, :, 1] <= self.ayar.parlama_s_esik
        )
        parlama_u8 = maske.astype(np.uint8) * 255
        if np.any(parlama_u8):
            parlama_u8 = cv2.dilate(parlama_u8, self._parlama_k)

        luma = cv2.cvtColor(bgr_kirpma, cv2.COLOR_BGR2LAB)[:, :, 0]
        oran = float(np.count_nonzero(parlama_u8)) / float(parlama_u8.size)
        if 0.0 < oran <= self.ayar.parlama_maks_oran:
            luma = cv2.inpaint(luma, parlama_u8, self.ayar.parlama_inpaint_r, cv2.INPAINT_TELEA)
        return luma, parlama_u8

    def _adaptif_gamma(self, luma: np.ndarray, haric_maske: np.ndarray) -> np.ndarray:
        gecerli = haric_maske == 0
        ornek = luma[gecerli] if np.count_nonzero(gecerli) > 100 else luma
        medyan = max(0.08, min(0.92, float(np.median(ornek)) / 255.0))
        gamma = math.log(self.ayar.gamma_hedef) / math.log(medyan)
        gamma = max(self.ayar.gamma_min, min(self.ayar.gamma_maks, gamma))
        if abs(gamma - 1.0) < 0.04:
            return luma
        tablo = np.arange(256, dtype=np.float32) / 255.0
        lut = np.clip((tablo**gamma) * 255.0, 0, 255).astype(np.uint8)
        return cv2.LUT(luma, lut)

    def _aydinlatma_bol(self, luma_bev: np.ndarray) -> np.ndarray:
        """Geniş gölgeleri düzleştirmek için 1/4 ölçekli hızlı aydınlatma bölme."""
        h, w = luma_bev.shape
        ds = max(1, self.ayar.aydinlatma_olcek)
        kucuk = cv2.resize(
            luma_bev, (max(16, w // ds), max(16, h // ds)), interpolation=cv2.INTER_AREA
        )
        arka_kucuk = cv2.GaussianBlur(
            kucuk, (0, 0), sigmaX=self.ayar.aydinlatma_sigma, borderType=cv2.BORDER_REPLICATE
        )
        arka = cv2.resize(arka_kucuk, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        arka = np.maximum(arka, 18.0)
        return np.clip((luma_bev.astype(np.float32) / arka) * 180.0, 0, 255).astype(np.uint8)

    def isle(self, kare_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        x0, y0, x1, y1 = self.bev.kaynak_kutu
        kirpma = kare_bgr[y0:y1, x0:x1]

        luma_k, parlama_k = self._parlama_bastir(kirpma)
        gamma_k = self._adaptif_gamma(luma_k, parlama_k)

        tam_luma = np.zeros((self.ayar.kare_yukseklik, self.ayar.kare_genislik), dtype=np.uint8)
        tam_parlama = np.zeros_like(tam_luma)
        tam_luma[y0:y1, x0:x1] = gamma_k
        tam_parlama[y0:y1, x0:x1] = parlama_k

        bev_luma = self.bev.bev_cevir(tam_luma, cv2.INTER_LINEAR, cv2.BORDER_REPLICATE)
        bev_parlama = self.bev.bev_cevir(tam_parlama, cv2.INTER_NEAREST, cv2.BORDER_CONSTANT)
        bev_parlama = cv2.bitwise_and(bev_parlama, self.bev.gecerli_maske)

        gecerli_sayi = max(1, int(np.count_nonzero(self.bev.gecerli_maske)))
        parlama_orani = float(np.count_nonzero(bev_parlama)) / float(gecerli_sayi)

        # BEV dış kenarlarını medyanla doldurarak aydınlatma bölmede beyaz hareyi önle
        gecerli_bool = self.bev.gecerli_maske > 0
        if np.any(gecerli_bool):
            dolgu = int(np.median(bev_luma[gecerli_bool]))
            bev_luma = bev_luma.copy()
            bev_luma[~gecerli_bool] = dolgu

        bev_duz = self._aydinlatma_bol(bev_luma)
        bev_gelismis = self.clahe.apply(bev_duz)

        k = self.ayar.blur_k
        yumusak = cv2.GaussianBlur(bev_gelismis, (k, k), 0)

        adaptif = cv2.adaptiveThreshold(
            yumusak,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            self.ayar.adaptif_blok,
            self.ayar.adaptif_c,
        )
        # Yatay black-hat dar koyu çizgileri güçlendirip geniş gölgeleri eler
        blackhat = cv2.morphologyEx(yumusak, cv2.MORPH_BLACKHAT, self._blackhat_k)
        _, bh_maske = cv2.threshold(blackhat, self.ayar.blackhat_min_esik, 255, cv2.THRESH_BINARY)

        maske = cv2.bitwise_and(adaptif, bh_maske)
        maske = cv2.bitwise_and(maske, self.bev.gecerli_maske)
        if np.any(bev_parlama):
            maske = cv2.bitwise_and(maske, cv2.bitwise_not(bev_parlama))

        maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, self._open_k)
        maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, self._close_k)
        maske = cv2.bitwise_and(maske, self.bev.gecerli_maske)
        return bev_gelismis, maske, bev_parlama, parlama_orani


class KonturDogrulayici:
    """Geometrik analiz ve iki taraflı omuz kontrastı ile yanlış hedef/gölge eleme."""

    def __init__(self, ayar: Ayarlar, gecerli_maske: np.ndarray) -> None:
        self.ayar = ayar
        self.gecerli_maske = gecerli_maske

    def _omuz_kontrasti(
        self,
        luma: np.ndarray,
        parlama: np.ndarray,
        gecerli: np.ndarray,
        cx_yerel: float,
        kalinlik: float,
        cizgi_maskesi: np.ndarray,
    ) -> float:
        ic_piksel = luma[(cizgi_maskesi > 0) & (parlama == 0)]
        if ic_piksel.size < 10:
            return 0.0
        ic_medyan = float(np.median(ic_piksel))

        w = luma.shape[1]
        yari = max(4, int(round(0.5 * kalinlik)))
        bosluk = max(3, self.ayar.omuz_bosluk_px // 2)
        gen = self.ayar.omuz_ornekleme_px

        lx1 = max(0, int(round(cx_yerel)) - yari - bosluk)
        lx0 = max(0, lx1 - gen)
        rx0 = min(w, int(round(cx_yerel)) + yari + bosluk)
        rx1 = min(w, rx0 + gen)

        def _ornek(a: int, b: int) -> Optional[float]:
            if b - a < 3:
                return None
            iyi = (gecerli[:, a:b] > 0) & (parlama[:, a:b] == 0) & (cizgi_maskesi[:, a:b] == 0)
            if int(np.count_nonzero(iyi)) < 12:
                return None
            return float(np.median(luma[:, a:b][iyi]))

        sol = _ornek(lx0, lx1)
        sag = _ornek(rx0, rx1)
        if sol is None and sag is None:
            return 0.0
        if sol is None:
            return max(0.0, sag - ic_medyan) * 0.75
        if sag is None:
            return max(0.0, sol - ic_medyan) * 0.75
        # Gerçek çizgi her iki komşu omuzdan da koyudur; gölge kenarı ise tek taraftan
        return min(sol, sag) - ic_medyan

    @staticmethod
    def _dusey_aci(rect: tuple) -> tuple[float, float, float]:
        (_, _), (rw, rh), aci = rect
        if rw <= rh:
            kalinlik, uzunluk, d_aci = rw, rh, aci
        else:
            kalinlik, uzunluk, d_aci = rh, rw, aci + 90.0
        while d_aci > 90.0:
            d_aci -= 180.0
        while d_aci < -90.0:
            d_aci += 180.0
        return float(kalinlik), float(uzunluk), float(d_aci)

    def degerlendir(
        self,
        tanim: SeritTanimi,
        roi_x0: int,
        roi_x1: int,
        maske_bev: np.ndarray,
        luma_bev: np.ndarray,
        parlama_bev: np.ndarray,
        tahmin_x: Optional[float],
        tahmin_egim: Optional[float],
    ) -> tuple[Optional[KonturAdayi], list[KonturAdayi]]:
        y0, y1 = tanim.y_bas, tanim.y_bit
        maske_r = maske_bev[y0:y1, roi_x0:roi_x1]
        luma_r = luma_bev[y0:y1, roi_x0:roi_x1]
        parlama_r = parlama_bev[y0:y1, roi_x0:roi_x1]
        gecerli_r = self.gecerli_maske[y0:y1, roi_x0:roi_x1]

        konturlar, _ = cv2.findContours(maske_r, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not konturlar:
            return None, []

        serit_alani = float(tanim.yukseklik * (roi_x1 - roi_x0))
        maks_alan = self.ayar.maks_alan_orani * float(tanim.yukseklik * self.ayar.bev_genislik)
        tahmin_aci = math.degrees(math.atan(tahmin_egim)) if tahmin_egim is not None else None
        gecici = np.zeros(maske_r.shape, dtype=np.uint8)

        adaylar: list[KonturAdayi] = []
        en_iyi: Optional[KonturAdayi] = None

        for cnt in konturlar:
            alan = float(cv2.contourArea(cnt))
            if alan < self.ayar.min_alan or alan > maks_alan:
                continue
            M = cv2.moments(cnt)
            if M["m00"] <= 1e-5:
                continue

            cx_y = M["m10"] / M["m00"]
            cy_y = M["m01"] / M["m00"]
            cx_bev = cx_y + roi_x0
            cy_bev = cy_y + y0
            cnt_bev = cnt + np.array([[[roi_x0, y0]]], dtype=cnt.dtype)

            kalinlik, uzunluk, aci = self._dusey_aci(cv2.minAreaRect(cnt))
            zarf_alani = max(1.0, float(cv2.contourArea(cv2.convexHull(cnt))))
            solidity = alan / zarf_alani

            aday = KonturAdayi(
                serit_indeks=tanim.indeks,
                kontur=cnt_bev,
                cx_bev=float(cx_bev),
                cy_bev=float(cy_bev),
                alan=alan,
                genislik=kalinlik,
                uzunluk=uzunluk,
                aci_derece=aci,
                solidity=solidity,
                omuz_kontrasti=0.0,
                parlama_orani=0.0,
            )

            if kalinlik < self.ayar.min_cizgi_kalinlik or kalinlik > self.ayar.maks_cizgi_kalinlik:
                aday.elenme_nedeni = f"en:{kalinlik:.0f}"
                adaylar.append(aday)
                continue
            if uzunluk < self.ayar.min_uzunluk:
                aday.elenme_nedeni = f"boy:{uzunluk:.0f}"
                adaylar.append(aday)
                continue
            if abs(aci) > self.ayar.maks_aci_derece:
                aday.elenme_nedeni = f"aci:{aci:.0f}"
                adaylar.append(aday)
                continue
            if solidity < self.ayar.min_solidity:
                aday.elenme_nedeni = f"dol:{solidity:.2f}"
                adaylar.append(aday)
                continue

            gecici.fill(0)
            cv2.drawContours(gecici, [cnt], -1, 255, thickness=-1)
            px_say = max(1, int(np.count_nonzero(gecici)))
            p_ortusme = float(np.count_nonzero((gecici > 0) & (parlama_r > 0))) / float(px_say)
            aday.parlama_orani = p_ortusme
            if p_ortusme > self.ayar.maks_parlama_ortusme:
                aday.elenme_nedeni = f"parla:{p_ortusme:.2f}"
                adaylar.append(aday)
                continue

            kontrast = self._omuz_kontrasti(luma_r, parlama_r, gecerli_r, cx_y, kalinlik, gecici)
            aday.omuz_kontrasti = kontrast
            if kontrast < self.ayar.min_omuz_kontrasti:
                aday.elenme_nedeni = f"golge:{kontrast:.1f}"
                adaylar.append(aday)
                continue

            if tahmin_x is not None:
                mesafe = abs(cx_bev - tahmin_x)
                if mesafe > self.ayar.maks_sicrama_px:
                    aday.elenme_nedeni = f"uzak:{mesafe:.0f}"
                    adaylar.append(aday)
                    continue
                yakinlik_skor = math.exp(-0.5 * (mesafe / 55.0) ** 2)
            else:
                mesafe = abs(cx_bev - 0.5 * self.ayar.bev_genislik)
                yakinlik_skor = math.exp(-0.5 * (mesafe / (0.45 * self.ayar.bev_genislik)) ** 2)

            en_skor = math.exp(-0.5 * ((kalinlik - self.ayar.nominal_kalinlik) / 18.0) ** 2)
            kontrast_skor = min(1.0, kontrast / 75.0)
            alan_skor = min(1.0, alan / max(1.0, 0.08 * serit_alani))
            aci_ref = tahmin_aci if tahmin_aci is not None else 0.0
            aci_yayilim = 30.0 if tahmin_aci is not None else 45.0
            aci_skor = math.exp(-0.5 * ((aci - aci_ref) / aci_yayilim) ** 2)

            aday.skor = (
                0.34 * yakinlik_skor
                + 0.24 * kontrast_skor
                + 0.16 * en_skor
                + 0.12 * solidity
                + 0.08 * aci_skor
                + 0.06 * alan_skor
            )
            aday.kabul = True
            adaylar.append(aday)
            if en_iyi is None or aday.skor > en_iyi.skor:
                en_iyi = aday

        return en_iyi, adaylar


class CokluROIYonetici:
    """BEV görüntüsünü yatay şeritlere böler ve dinamik ROI penceresi hesaplar."""

    def __init__(self, ayar: Ayarlar) -> None:
        self.ayar = ayar
        self.seritler: list[SeritTanimi] = []
        serit_h = ayar.bev_yukseklik // ayar.serit_sayisi
        for i in range(ayar.serit_sayisi):
            y_bit = ayar.bev_yukseklik - i * serit_h
            y_bas = 0 if i == ayar.serit_sayisi - 1 else y_bit - serit_h
            self.seritler.append(
                SeritTanimi(indeks=i, y_bas=y_bas, y_bit=y_bit, agirlik=ayar.serit_agirliklari[i])
            )
        self.y_ref = self.seritler[0].y_merkez

    def roi_penceresi(
        self,
        tanim: SeritTanimi,
        durum: TakipDurumu,
        tahmin_x: Optional[float],
        std_px: float,
    ) -> tuple[int, int]:
        bw = self.ayar.bev_genislik
        if tahmin_x is None or durum in (TakipDurumu.BASLATILIYOR, TakipDurumu.KAYIP):
            return 0, bw
        if durum == TakipDurumu.TAKIPLENIYOR and std_px <= self.ayar.roi_kilit_std_esik:
            yari = self.ayar.roi_dar_yari + tanim.indeks * 12
        else:
            yari = self.ayar.roi_orta_yari + tanim.indeks * 16
        x0 = max(0, int(round(tahmin_x - yari)))
        x1 = min(bw, int(round(tahmin_x + yari)))
        return (0, bw) if (x1 - x0) < 60 else (x0, x1)


class CizgiKalmanFiltresi:
    """dt-uyumlu 4 durumlu Kalman filtresi: [cx_ref, vx, egim, v_egim]."""

    def __init__(self, ayar: Ayarlar) -> None:
        self.ayar = ayar
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float32
        )
        self.durum = TakipDurumu.BASLATILIYOR
        self.baslatildi = False
        self.son_zaman: Optional[float] = None
        self.tahmin_kare = 0
        self.ardisik_red = 0
        self.son_d2 = 0.0
        self.son_reddedildi = False
        self.kf.statePost = np.array(
            [[0.5 * ayar.bev_genislik], [0.0], [0.0], [0.0]], dtype=np.float32
        )
        self.kf.errorCovPost = np.diag([4000.0, 800.0, 0.5, 0.2]).astype(np.float32)

    def _hareket_modeli_guncelle(self, dt: float) -> None:
        self.kf.transitionMatrix = np.array(
            [
                [1.0, dt, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, dt],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        dt2, dt3, dt4 = dt * dt, dt**3, dt**4
        qx, qs = self.ayar.kf_ivme_x, self.ayar.kf_ivme_egim
        self.kf.processNoiseCov = np.array(
            [
                [0.25 * dt4 * qx, 0.5 * dt3 * qx, 0.0, 0.0],
                [0.5 * dt3 * qx, dt2 * qx, 0.0, 0.0],
                [0.0, 0.0, 0.25 * dt4 * qs, 0.5 * dt3 * qs],
                [0.0, 0.0, 0.5 * dt3 * qs, dt2 * qs],
            ],
            dtype=np.float32,
        )

    def tahmin(self, zaman: float) -> tuple[float, float, float]:
        if self.son_zaman is None:
            dt = 1.0 / 30.0
        else:
            dt = max(self.ayar.kf_min_dt, min(self.ayar.kf_maks_dt, zaman - self.son_zaman))
        self.son_zaman = zaman
        if not self.baslatildi:
            return 0.5 * self.ayar.bev_genislik, 0.0, math.sqrt(4000.0)
        self._hareket_modeli_guncelle(dt)
        pred = self.kf.predict()
        std_x = math.sqrt(max(1.0, float(self.kf.errorCovPre[0, 0])))
        return float(pred[0, 0]), float(pred[2, 0]), std_x

    def x_tahmini(self, y: float, y_ref: float) -> Optional[float]:
        if not self.baslatildi or self.durum == TakipDurumu.KAYIP:
            return None
        return float(self.kf.statePre[0, 0]) + float(self.kf.statePre[2, 0]) * (y - y_ref)

    def _olcumden_baslat(self, olcum: Olcum) -> None:
        egim0 = float(olcum.egim) if olcum.egim is not None else 0.0
        self.kf.statePost = np.array([[olcum.cx_ref], [0.0], [egim0], [0.0]], dtype=np.float32)
        egim_var = 0.06 if olcum.egim is not None else 0.5
        self.kf.errorCovPost = np.diag([225.0, 400.0, egim_var, 0.25]).astype(np.float32)
        self.baslatildi = True
        self.tahmin_kare = 0
        self.ardisik_red = 0
        self.son_d2 = 0.0
        self.son_reddedildi = False
        self.durum = TakipDurumu.TAKIPLENIYOR

    def guncelle(self, olcum: Olcum) -> tuple[float, float, float]:
        self.son_reddedildi = False
        if not olcum.gecerli:
            return self._olcumsuz_ilerle()
        if not self.baslatildi or self.durum == TakipDurumu.KAYIP:
            self._olcumden_baslat(olcum)
            return self.mevcut_tahmin()

        kalite_carpan = 1.0 / max(0.25, olcum.guven)
        var_x = (self.ayar.kf_olcum_std_x**2) * kalite_carpan
        var_egim = (self.ayar.kf_olcum_std_egim**2) * kalite_carpan
        x_pre = self.kf.statePre.astype(np.float64)
        p_pre = self.kf.errorCovPre.astype(np.float64)

        if olcum.egim is not None:
            H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
            z = np.array([[olcum.cx_ref], [olcum.egim]], dtype=np.float64)
            R = np.diag([var_x, var_egim]).astype(np.float64)
            kapi = self.ayar.kf_kapi_2b
        else:
            H = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
            z = np.array([[olcum.cx_ref]], dtype=np.float64)
            R = np.array([[var_x]], dtype=np.float64)
            kapi = self.ayar.kf_kapi_1b

        yenilik = z - H @ x_pre
        S = H @ p_pre @ H.T + R
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            S_inv = np.linalg.pinv(S)
        d2 = float((yenilik.T @ S_inv @ yenilik)[0, 0])
        self.son_d2 = d2

        if d2 > kapi:
            self.ardisik_red += 1
            self.son_reddedildi = True
            if self.ardisik_red >= self.ayar.kf_maks_ardisik_red:
                self._olcumden_baslat(olcum)
                return self.mevcut_tahmin()
            return self._olcumsuz_ilerle()

        self.ardisik_red = 0
        self.tahmin_kare = 0
        self.durum = TakipDurumu.TAKIPLENIYOR

        if olcum.egim is not None:
            self.kf.measurementNoiseCov = R.astype(np.float32)
            self.kf.correct(z.astype(np.float32))
        else:
            # Tek şeritli durumda eğimi bozmamak için Joseph-formu 1B güncelleme
            K = p_pre @ H.T @ S_inv
            I_KH = np.eye(4, dtype=np.float64) - K @ H
            self.kf.statePost = (x_pre + K @ yenilik).astype(np.float32)
            self.kf.errorCovPost = (I_KH @ p_pre @ I_KH.T + K @ R @ K.T).astype(np.float32)

        maks_egim = math.tan(math.radians(self.ayar.maks_aci_derece))
        self.kf.statePost[2, 0] = float(np.clip(self.kf.statePost[2, 0], -maks_egim, maks_egim))
        return self.mevcut_tahmin()

    def _olcumsuz_ilerle(self) -> tuple[float, float, float]:
        if not self.baslatildi:
            self.durum = TakipDurumu.BASLATILIYOR
            return 0.5 * self.ayar.bev_genislik, 0.0, math.sqrt(4000.0)
        self.tahmin_kare += 1
        post = self.kf.statePre.copy()
        post[1, 0] *= self.ayar.kf_hiz_sonumleme
        post[3, 0] *= self.ayar.kf_hiz_sonumleme
        post[0, 0] = float(np.clip(post[0, 0], 0.0, float(self.ayar.bev_genislik)))
        self.kf.statePost = post
        self.kf.errorCovPost = self.kf.errorCovPre.copy()
        self.durum = (
            TakipDurumu.KAYIP
            if self.tahmin_kare > self.ayar.kf_maks_tahmin_kare
            else TakipDurumu.TAHMIN
        )
        return self.mevcut_tahmin()

    def mevcut_tahmin(self) -> tuple[float, float, float]:
        std_x = math.sqrt(max(1.0, float(self.kf.errorCovPost[0, 0])))
        return float(self.kf.statePost[0, 0]), float(self.kf.statePost[2, 0]), std_x


class CizgiTakipHatti:
    """Tüm görüntü işleme ve Kalman takip adımlarını birleştiren ana sınıf."""

    def __init__(self, ayar: Optional[Ayarlar] = None) -> None:
        self.ayar = ayar or Ayarlar()
        self.bev = KusBakisiDonusturucu(self.ayar)
        self.on_isleyici = IsikOnIsleyici(self.ayar, self.bev)
        self.roi = CokluROIYonetici(self.ayar)
        self.dogrulayici = KonturDogrulayici(self.ayar, self.bev.gecerli_maske)
        self.kalman = CizgiKalmanFiltresi(self.ayar)
        self._ema_fps = 0.0

    def _olcum_birlestir(self, sonuclar: list[SeritSonucu]) -> Olcum:
        ys, xs, ws = [], [], []
        for s in sonuclar:
            if s.en_iyi is not None:
                ys.append(s.en_iyi.cy_bev - self.roi.y_ref)
                xs.append(s.en_iyi.cx_bev)
                ws.append(s.tanim.agirlik * max(0.25, s.en_iyi.skor))
        if not xs:
            return Olcum(gecerli=False)

        ya, xa, wa = np.asarray(ys), np.asarray(xs), np.asarray(ws)
        toplam_w = float(np.sum(wa))
        egim: Optional[float] = None
        egrilik = 0.0

        if len(xa) >= 2 and float(np.ptp(ya)) > 25.0:
            y_ort = float(np.sum(wa * ya) / toplam_w)
            x_ort = float(np.sum(wa * xa) / toplam_w)
            dy, dx = ya - y_ort, xa - x_ort
            payda = float(np.sum(wa * dy * dy))
            if payda > 1e-4:
                maks_egim = math.tan(math.radians(self.ayar.maks_aci_derece))
                egim = float(np.clip(np.sum(wa * dy * dx) / payda, -maks_egim, maks_egim))
                cx_ref = x_ort - egim * y_ort
            else:
                cx_ref = x_ort
            if len(xa) >= 3 and float(np.ptp(ya)) > 80.0:
                try:
                    katsayi = np.polyfit(ya, xa, deg=2, w=np.sqrt(wa))
                    egrilik = float(2.0 * katsayi[0])
                except np.linalg.LinAlgError:
                    egrilik = 0.0
        else:
            cx_ref = float(np.sum(wa * xa) / toplam_w)

        cx_ref = float(np.clip(cx_ref, 0.0, float(self.ayar.bev_genislik)))
        guven = float(np.clip(toplam_w / max(1e-5, sum(self.ayar.serit_agirliklari)), 0.1, 1.0))
        return Olcum(True, cx_ref, egim, egrilik, len(xa), guven)

    def _ciz(
        self,
        kare_bgr: np.ndarray,
        bev_gelismis: np.ndarray,
        sonuclar: list[SeritSonucu],
        durum: TakipDurumu,
        cx: float,
        egim: float,
        std_x: float,
        sapma_px: float,
        aci_deg: float,
        guven: float,
        roi_orani: float,
        parlama_orani: float,
        ms: float,
        fps: float,
        red: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        vis_bev = cv2.cvtColor(bev_gelismis, cv2.COLOR_GRAY2BGR)
        bw, bh = self.ayar.bev_genislik, self.ayar.bev_yukseklik
        cv2.line(vis_bev, (bw // 2, 0), (bw // 2, bh), (70, 130, 70), 1, cv2.LINE_AA)

        for s in sonuclar:
            kutu_renk = (0, 200, 255) if s.genisletildi else (255, 220, 0)
            cv2.rectangle(vis_bev, (s.roi_x0, s.tanim.y_bas), (s.roi_x1 - 1, s.tanim.y_bit - 1), kutu_renk, 1)
            cv2.line(vis_bev, (0, s.tanim.y_bas), (bw, s.tanim.y_bas), (65, 65, 65), 1)
            if self.ayar.redleri_goster:
                for a in s.adaylar:
                    if not a.kabul:
                        cv2.drawContours(vis_bev, [a.kontur], -1, (0, 110, 255), 1)
                        cv2.putText(
                            vis_bev, a.elenme_nedeni, (int(a.cx_bev) - 18, int(a.cy_bev) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 140, 255), 1, cv2.LINE_AA,
                        )
            if s.en_iyi is not None:
                cv2.drawContours(vis_bev, [s.en_iyi.kontur], -1, (0, 230, 0), 2)
                cv2.circle(vis_bev, (int(round(s.en_iyi.cx_bev)), int(round(s.en_iyi.cy_bev))), 5, (0, 255, 0), -1)

        vis_kam = kare_bgr.copy()
        cv2.line(vis_kam, (self.ayar.kare_genislik // 2, 0), (self.ayar.kare_genislik // 2, self.ayar.kare_yukseklik), (0, 180, 0), 1)
        cv2.polylines(vis_kam, [self.bev.kaynak_dortgen.astype(np.int32)], True, (255, 210, 0), 2, cv2.LINE_AA)

        for s in sonuclar:
            if s.en_iyi is not None:
                p = self.bev.kameraya_yansit(np.array([[s.en_iyi.cx_bev, s.en_iyi.cy_bev]], dtype=np.float32))[0]
                cv2.circle(vis_kam, (int(round(p[0])), int(round(p[1]))), 5, (0, 255, 0), -1)

        if durum in (TakipDurumu.TAKIPLENIYOR, TakipDurumu.TAHMIN):
            renk = (255, 80, 0) if durum == TakipDurumu.TAKIPLENIYOR else (0, 165, 255)
            ys_o = np.linspace(0, bh - 1, 20, dtype=np.float32)
            xs_o = cx + egim * (ys_o - self.roi.y_ref)
            pts_bev = np.column_stack([xs_o, ys_o]).astype(np.float32)

            sol_p = np.column_stack([xs_o - std_x, ys_o]).astype(np.int32)
            sag_p = np.column_stack([xs_o + std_x, ys_o]).astype(np.int32)
            katman = vis_bev.copy()
            cv2.fillPoly(katman, [np.vstack([sol_p, sag_p[::-1]])], renk)
            cv2.addWeighted(katman, 0.16, vis_bev, 0.84, 0, vis_bev)
            cv2.polylines(vis_bev, [pts_bev.astype(np.int32)], False, renk, 3, cv2.LINE_AA)
            cv2.circle(vis_bev, (int(round(cx)), int(round(self.roi.y_ref))), 7, (0, 0, 255), -1)

            pts_kam = self.bev.kameraya_yansit(pts_bev)
            cv2.polylines(vis_kam, [pts_kam.astype(np.int32)], False, renk, 3, cv2.LINE_AA)
            merkez_kam = self.bev.kameraya_yansit(np.array([[cx, self.roi.y_ref]], dtype=np.float32))[0]
            cv2.circle(vis_kam, (int(round(merkez_kam[0])), int(round(merkez_kam[1]))), 7, (0, 0, 255), -1)

        hud = vis_kam.copy()
        cv2.rectangle(hud, (8, 8), (315, 114), (20, 20, 20), -1)
        cv2.addWeighted(hud, 0.65, vis_kam, 0.35, 0, vis_kam)
        renk_durum = {
            TakipDurumu.TAKIPLENIYOR: (0, 255, 0),
            TakipDurumu.TAHMIN: (0, 180, 255),
            TakipDurumu.BASLATILIYOR: (220, 220, 220),
            TakipDurumu.KAYIP: (0, 0, 255),
        }[durum]
        aktif = sum(1 for s in sonuclar if s.en_iyi is not None)
        kapi_not = " [KAPI!]" if red else ""
        satirlar = [
            (f"DURUM: {durum.value}{kapi_not} ({aktif}/{len(sonuclar)} serit)", renk_durum),
            (f"Sapma: {sapma_px:+6.1f} px   Aci: {aci_deg:+5.1f} deg", (255, 255, 255)),
            (f"Guven: {guven*100:3.0f}%  ROI: {roi_orani*100:3.0f}%  Parla: {parlama_orani*100:4.1f}%", (220, 220, 220)),
            (f"FPS: {fps:4.1f}  Sure: {ms:4.1f} ms  Std: {std_x:4.1f} px", (200, 220, 255)),
        ]
        for i, (yazi, r) in enumerate(satirlar):
            cv2.putText(vis_kam, yazi, (16, 30 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, r, 1, cv2.LINE_AA)
        return vis_kam, vis_bev

    def kare_isle(self, kare_bgr: np.ndarray, zaman: Optional[float] = None) -> TakipSonucu:
        t0 = time.perf_counter()
        simdi = zaman if zaman is not None else t0
        if kare_bgr is None or kare_bgr.size == 0:
            raise ValueError("Boş görüntü karesi alındı.")
        if kare_bgr.shape[1] != self.ayar.kare_genislik or kare_bgr.shape[0] != self.ayar.kare_yukseklik:
            kare_bgr = cv2.resize(kare_bgr, (self.ayar.kare_genislik, self.ayar.kare_yukseklik))

        bev_gelismis, bev_maske, bev_parlama, parlama_orani = self.on_isleyici.isle(kare_bgr)
        _, tahmin_egim, tahmin_std = self.kalman.tahmin(simdi)

        sonuclar: list[SeritSonucu] = []
        aktif_alan = 0
        for tanim in self.roi.seritler:
            tx = self.kalman.x_tahmini(tanim.y_merkez, self.roi.y_ref)
            rx0, rx1 = self.roi.roi_penceresi(tanim, self.kalman.durum, tx, tahmin_std)
            genisletildi = False
            en_iyi, adaylar = self.dogrulayici.degerlendir(
                tanim, rx0, rx1, bev_maske, bev_gelismis, bev_parlama,
                tx, tahmin_egim if self.kalman.baslatildi else None,
            )
            if en_iyi is None and self.ayar.roi_tam_tarama_yedek and (rx0 > 0 or rx1 < self.ayar.bev_genislik):
                genisletildi = True
                rx0, rx1 = 0, self.ayar.bev_genislik
                en_iyi, adaylar = self.dogrulayici.degerlendir(
                    tanim, rx0, rx1, bev_maske, bev_gelismis, bev_parlama,
                    tx, tahmin_egim if self.kalman.baslatildi else None,
                )
            aktif_alan += tanim.yukseklik * (rx1 - rx0)
            sonuclar.append(SeritSonucu(tanim, rx0, rx1, genisletildi, en_iyi, adaylar))

        roi_orani = float(aktif_alan) / float(max(1, self.ayar.bev_genislik * self.ayar.bev_yukseklik))
        olcum = self._olcum_birlestir(sonuclar)
        cx, egim, std_x = self.kalman.guncelle(olcum)

        merkez = 0.5 * self.ayar.bev_genislik
        sapma_px = cx - merkez
        norm_hata = float(np.clip(sapma_px / merkez, -1.0, 1.0))
        aci_deg = math.degrees(math.atan(egim))
        sapma_m = sapma_px * self.ayar.piksel_basi_metre if self.ayar.piksel_basi_metre else None

        ms = (time.perf_counter() - t0) * 1000.0
        anlik_fps = 1000.0 / max(0.5, ms)
        self._ema_fps = anlik_fps if self._ema_fps == 0.0 else 0.85 * self._ema_fps + 0.15 * anlik_fps

        vis_kam, vis_bev = self._ciz(
            kare_bgr, bev_gelismis, sonuclar, self.kalman.durum, cx, egim, std_x,
            sapma_px, aci_deg, olcum.guven, roi_orani, parlama_orani, ms, self._ema_fps,
            self.kalman.son_reddedildi,
        )
        return TakipSonucu(
            simdi, self.kalman.durum, sapma_px, norm_hata, aci_deg, olcum.egrilik,
            olcum.guven, olcum.serit_sayisi, len(sonuclar), roi_orani, parlama_orani,
            ms, self._ema_fps, std_x, self.kalman.son_d2, self.kalman.son_reddedildi,
            sapma_m, bev_maske, bev_gelismis, sonuclar, vis_kam, vis_bev,
        )


def demo_karesi_uret(idx: int, ayar: Ayarlar, bev: KusBakisiDonusturucu) -> tuple[np.ndarray, float]:
    """Gölge, parlama, sahte leke, yatay çizgi ve kısa kapanma içeren test karesi."""
    bw, bh = ayar.bev_genislik, ayar.bev_yukseklik
    t = idx / 30.0
    rng = np.random.default_rng(1000 + (idx % 3))
    zemin = np.clip(
        np.full((bh, bw, 3), (188, 194, 200), dtype=np.float32)
        + rng.normal(0.0, 4.0, (bh, bw, 1)).astype(np.float32),
        0, 255,
    ) * (1.0 + 0.16 * math.sin(t * 1.1))

    sapma_gercek = 65.0 * math.sin(t * 1.0)
    egim_gercek = 0.28 * math.cos(t * 0.7)
    ys = np.arange(bh, dtype=np.float32)
    y_ref = bh - 0.5 * (bh // ayar.serit_sayisi)
    if not (90 <= idx <= 98):
        xs = 0.5 * bw + sapma_gercek + egim_gercek * (ys - y_ref)
        cv2.polylines(zemin, [np.column_stack([xs, ys]).astype(np.int32)], False, (32, 34, 38), 22, cv2.LINE_AA)

    seam_y = int((idx * 4) % bh)
    cv2.line(zemin, (0, seam_y), (bw, seam_y), (60, 62, 66), 10)
    bx, by = int(75 + 25 * math.sin(t * 0.6)), int(260 + 50 * math.cos(t * 0.8))
    cv2.rectangle(zemin, (bx - 36, by - 50), (bx + 36, by + 50), (42, 44, 48), -1)

    yy, xx = np.mgrid[0:bh, 0:bw]
    golge = 1.0 / (1.0 + np.exp(-(xx + 0.45 * yy - (210.0 + 25.0 * math.sin(t * 0.5))) / 12.0))
    zemin *= (1.0 - 0.42 * golge[..., None])

    parlama = np.zeros((bh, bw), dtype=np.float32)
    cv2.ellipse(
        parlama,
        (int(0.5 * bw + sapma_gercek + 18.0 * math.sin(t * 1.9)), int(220 + 60 * math.cos(t * 0.9))),
        (38, 22), 18, 0, 360, 1.0, -1,
    )
    zemin = np.clip(zemin + cv2.GaussianBlur(parlama, (0, 0), 9)[..., None] * 185.0, 0, 255).astype(np.uint8)

    kamera = np.full((ayar.kare_yukseklik, ayar.kare_genislik, 3), (125, 130, 135), dtype=np.uint8)
    cv2.warpPerspective(
        zemin, bev.M_ters, (ayar.kare_genislik, ayar.kare_yukseklik),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT, dst=kamera,
    )
    return kamera, float(sapma_gercek)


def panel_birlestir(s: TakipSonucu) -> np.ndarray:
    maske_bgr = cv2.cvtColor(s.bev_maske, cv2.COLOR_GRAY2BGR)
    cv2.putText(s.gorsel_bev, "BEV + Multi-ROI + Kalman", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(maske_bgr, "Temiz Ikili Maske", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
    return np.hstack([s.gorsel_kamera, s.gorsel_bev, maske_bgr])


def kamera_ac(kaynak: int | str) -> cv2.VideoCapture:
    """Windows'ta hızlı açılış için önce CAP_DSHOW dener, olmazsa varsayılana döner."""
    if isinstance(kaynak, int) and sys.platform == "win32":
        cap = cv2.VideoCapture(kaynak, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(kaynak)


def arguman_ayristir(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gelişmiş Çizgi Takip Sistemi (Kalman + BEV + Multi-ROI)")
    p.add_argument("--source", default="1", help="Kamera no (varsayılan: 1), video yolu veya 'demo'.")
    p.add_argument("--frames", type=int, default=0, help="Maks kare (0 = sınırsız, demo için 150).")
    p.add_argument("--output", default="", help="Opsiyonel çıktı video yolu (.mp4/.avi).")
    p.add_argument("--headless", action="store_true", help="Pencere açmadan çalıştır.")
    p.add_argument("--debug-rejects", action="store_true", help="Elenen konturları ve nedenlerini çiz.")
    p.add_argument("--mpp", type=float, default=None, help="Metre / BEV piksel kalibrasyon katsayısı.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = arguman_ayristir(argv)
    ayar = Ayarlar(redleri_goster=args.debug_rejects, piksel_basi_metre=args.mpp)
    hat = CizgiTakipHatti(ayar)

    demo_mu = str(args.source).lower() == "demo"
    maks_kare = args.frames if args.frames > 0 else (150 if demo_mu else 0)
    cap: Optional[cv2.VideoCapture] = None
    yazici: Optional[cv2.VideoWriter] = None

    if not demo_mu:
        kaynak: int | str = int(args.source) if str(args.source).isdigit() else args.source
        cap = kamera_ac(kaynak)
        if not cap.isOpened():
            LOGGER.error("Görüntü kaynağı açılamadı: %s", args.source)
            return 1
        if isinstance(kaynak, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, ayar.kare_genislik)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ayar.kare_yukseklik)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    idx = 0
    hatalar: list[float] = []
    sureler: list[float] = []

    try:
        while maks_kare == 0 or idx < maks_kare:
            if demo_mu:
                kare, gercek = demo_karesi_uret(idx, ayar, hat.bev)
                zaman = idx / 30.0
            else:
                assert cap is not None
                tamam, kare = cap.read()
                if not tamam or kare is None:
                    LOGGER.warning("Kameradan kare alınamadı (kare %d).", idx)
                    break
                gercek = None
                zaman = time.perf_counter()

            sonuc = hat.kare_isle(kare, zaman=zaman)
            sureler.append(sonuc.islem_ms)
            if gercek is not None and sonuc.durum in (TakipDurumu.TAKIPLENIYOR, TakipDurumu.TAHMIN):
                hatalar.append(abs(sonuc.sapma_px - gercek))

            if args.output or not args.headless:
                pano = panel_birlestir(sonuc)
                if args.output:
                    if yazici is None:
                        h, w = pano.shape[:2]
                        yazici = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
                        if not yazici.isOpened():
                            LOGGER.error("Çıktı videosu açılamadı: %s", args.output)
                            return 1
                    yazici.write(pano)
                if not args.headless:
                    cv2.imshow("Takip - Gelismis Cizgi Takip", pano)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
            idx += 1
    except KeyboardInterrupt:
        LOGGER.info("Kullanıcı tarafından durduruldu.")
    finally:
        if cap is not None:
            cap.release()
        if yazici is not None:
            yazici.release()
        if not args.headless:
            cv2.destroyAllWindows()

    if sureler:
        ort_ms = float(np.mean(sureler))
        mesaj = f"{idx} kare işlendi | Ortalama: {ort_ms:.2f} ms ({1000.0/ort_ms:.1f} FPS)"
        if hatalar:
            mesaj += f" | Demo MAE: {float(np.mean(hatalar)):.2f} px | Maks hata: {float(np.max(hatalar)):.2f} px"
        LOGGER.info(mesaj)
    return 0


if __name__ == "__main__":
    sys.exit(main())