
import cv2
import numpy as np
import math

vid = cv2.VideoCapture(0)
     
while(1):
        
    try:  

        ret, frame = vid.read()
        frame=cv2.flip(frame,1)
        #veri tipi
        kernel = np.ones((3,3),np.uint8)
        #belirli bir bölgeyi al
        roi=frame[100:300, 100:300]
        
        #alt üst noktaları, rengi kalınlığı
        cv2.rectangle(frame,(100,100),(300,300),(0,255,0),0)  
        #rengi ayırmak için hsv moduna çevir
        #deri rengini ayırma
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        
        #derinin alt değeri 
        lower_skin = np.array([0,20,70], dtype=np.uint8)
        #derinin üst değeri
        upper_skin = np.array([20,255,255], dtype=np.uint8)
        #roi deki değeri ayırma
        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        
   
        #beyazlaştırma değeri
        mask = cv2.dilate(mask,kernel,iterations = 4)
        #görüntü temizleme blur yapma
        mask = cv2.GaussianBlur(mask,(5,5),100) 
        
        #sınır çizgileri belirleme
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        #max alanı imput değerinin en büyük değerini döndürme
        cnt = max(contours, key = lambda x: cv2.contourArea(x))
        #sınır değerlerini daha iyi belrginleştirmek için
        epsilon = 0.0005*cv2.arcLength(cnt,True)
        approx= cv2.approxPolyDP(cnt,epsilon,True)
       
        #elin dışına dış bükey değer oluşturma
        hull = cv2.convexHull(cnt)
        #hull alanı contour ile
        areaHull = cv2.contourArea(hull)
        #elin alanı
        areaCnt = cv2.contourArea(cnt)
        #elin olmadığı alan yüzdesini bulma
        areaRatio=((areaHull-areaCnt)/areaCnt)*100
        #kusurları bulma 
        hull = cv2.convexHull(approx, returnPoints=False)
        defects = cv2.convexityDefects(approx, hull)
        
        l=0
        #başlangış bitiş değerlerini belirltme
        for i in range(defects.shape[0]):
            s,e,f,d = defects[i,0]
            start = tuple(approx[s][0])
            end = tuple(approx[e][0])
            far = tuple(approx[f][0])
            
            #a b c kenarlarına ulaşma
            a = math.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
            b = math.sqrt((far[0] - start[0])**2 + (far[1] - start[1])**2)
            c = math.sqrt((end[0] - far[0])**2 + (end[1] - far[1])**2)
            #alan
            s = (a+b+c)/2
            ar = math.sqrt(s*(s-a)*(s-b)*(s-c))
            #mesafe            
            d=(2*ar)/a
            #iki kenar arası açı kural
            angle = math.acos((b**2 + c**2 - a**2)/(2*b*c)) * 57
            
                #90dereceden küçük ve 30 dereceden büyükse çember çiz
            if angle <= 90 and d>30:
                l += 1
                cv2.circle(roi, far, 3, [255,0,0], -1)
            #♥başlangıç bitiş noktası belir.
            cv2.line(roi,start, end, [0,255,0], 2)
            
            
        l+=1
        #yazı tanımlama
        font = cv2.FONT_HERSHEY_SIMPLEX
        if l==1:
            if areaCnt<2000:
                cv2.putText(frame,'elinizi kutuya yerlestirin ',(0,50), font, 1, (0,0,255), 3, cv2.LINE_AA)
            else:
                if areaRatio<12:
                    cv2.putText(frame,'Kutan Hoca :) ',(0,50), font, 2, (0,0,255), 3, cv2.LINE_AA)
                elif areaRatio<17.5:
                    cv2.putText(frame,'tamam',(0,50), font, 2, (0,0,255), 3, cv2.LINE_AA)
                   
                else:
                    cv2.putText(frame,'1',(0,50), font, 2, (0,0,255), 3, cv2.LINE_AA)
                    
        elif l==2:
            cv2.putText(frame,'2',(0,50), font, 2, (0,0,255), 3, cv2.LINE_AA)
            
        elif l==3:
         
              if areaRatio<27:
                    cv2.putText(frame,'3',(0,50), font, 2, (0,0,255), 3, cv2.LINE_AA)
              else:
                    cv2.putText(frame,'super',(0,50), font, 2, (0,0,255), 3, cv2.LINE_AA)
                    
        elif l==4:
            cv2.putText(frame,'4',(0,50), font, 2, (0,0,255), 3, cv2.LINE_AA)
            
        elif l==5:
            cv2.putText(frame,'5',(0,50), font, 2, (0,0,255), 3, cv2.LINE_AA)
            
        elif l==6:
            cv2.putText(frame,'anlaşılmadı',(0,50), font, 2, (0,0,255), 3, cv2.LINE_AA)
            
            
        else :
            cv2.putText(frame,'yeniden konumlandır',(10,50), font, 2, (0,0,255), 3, cv2.LINE_AA)
       
            
        cv2.imshow('mask',mask)
        cv2.imshow('frame',frame)
    except:
        pass
        
    #esc yazdığında kapat
    k = cv2.waitKey(5) & 0xFF
    if k == 27:
        break
    
cv2.destroyAllWindows()
vid.release()    
    
