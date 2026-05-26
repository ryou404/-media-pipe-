import cv2
import mediapipe as mp
import os

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

landmark_style = mp_drawing.DrawingSpec(color=(71, 172, 234), thickness=2, circle_radius=3)
connection_style = mp_drawing.DrawingSpec(color=(133, 84, 43), thickness=2, circle_radius=2)

def main():
    image_path = 'test.jpg' 
    output_path = 'result.jpg'

    if not os.path.exists(image_path):
        print(f"【系統提示】找不到圖片檔案：'{image_path}'。請確認圖片與程式碼位於同一資料夾。")
        return

    image = cv2.imread(image_path)
    print("【系統提示】圖片讀取成功，開始執行姿態偵測...")

    with mp_pose.Pose(
        static_image_mode=True,       
        model_complexity=2,           
        min_detection_confidence=0.5) as pose:

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        if results.pose_landmarks:
            print("【系統提示】成功偵測到人體特徵點，正在繪製骨架...")
            mp_drawing.draw_landmarks(
                image, 
                results.pose_landmarks, 
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=landmark_style,
                connection_drawing_spec=connection_style
            )
        else:
            print("【系統提示】圖片中未能偵測到明顯的人體特徵點。")

        cv2.imwrite(output_path, image)
        print(f"【系統提示】處理完成！結果已儲存為 '{output_path}'")

        cv2.imshow('MediaPipe Pose Detection - Assignment', image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()