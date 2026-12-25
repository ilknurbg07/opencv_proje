import cv2

cap = cv2.VideoCapture(1)  # senin kameran 1 numarada

while True:
  tamam, kare = cap.read()
  if not tamam:
    print("Kameradan görüntü alınamadı")
    break
  kare = cv2.resize(kare, (640, 480))

  # gri ve eşikleme
  gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
  gri = cv2.GaussianBlur(gri, (5, 5), 0)
  maske = cv2.adaptiveThreshold(
      gri,
      255,
      cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
      cv2.THRESH_BINARY_INV,
      21,  # blockSize (tek sayı olmalı: 11, 15, 21, 31...)
      10,  # C sabiti (gürültüyü azaltmak için artırılır)
  )
  cekirdek = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
  maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, cekirdek)

  # alt yarıdaki en büyük leke
  alt = maske[240:, :]
  konturlar, _ = cv2.findContours(
      alt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )

  yazi = "cizgi yok"
  if konturlar:
    en_buyuk = max(konturlar, key=cv2.contourArea)
    M = cv2.moments(en_buyuk)
    if M["m00"] > 500:
      x = int(M["m10"] / M["m00"])
      y = int(M["m01"] / M["m00"]) + 240
      sapma = x - 320
      yazi = f"sapma: {sapma:+d} px"
      cv2.circle(kare, (x, y), 8, (0, 0, 255), -1)

  cv2.line(kare, (320, 0), (320, 480), (0, 255, 0), 2)
  cv2.putText(kare, yazi, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
  cv2.imshow("takip", kare)
  cv2.imshow("maske", maske)
  if cv2.waitKey(1) & 0xFF == ord("q"):
    break

cap.release()
cv2.destroyAllWindows()
