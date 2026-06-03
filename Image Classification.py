import cv2
import os
import shutil
import matplotlib.pyplot as plt

# EN: Set the input folder that contains the original images.
# CN: 设置存放原始图片的输入文件夹。
# JP: 元の画像が保存されている入力フォルダを設定する。
input_folder = "/Users/orange/Documents/git-study/images for test"

# EN: Get the parent folder of the input image folder.
# CN: 获取输入图片文件夹的上一级文件夹。
# JP: 入力画像フォルダの親フォルダを取得する。
base_folder = os.path.dirname(input_folder)

# EN: Set the output folder for images with detected human faces.
# CN: 设置保存检测到人脸图片的输出文件夹。
# JP: 検出された人の顔がある画像を保存する出力フォルダを設定する。
with_portrait_folder = os.path.join(base_folder, "with_portrait")

# EN: Set the output folder for images without detected human faces.
# CN: 设置保存没有检测到人脸图片的输出文件夹。
# JP: 検出された人の顔がない画像を保存する出力フォルダを設定する。
without_portrait_folder = os.path.join(base_folder, "without_portrait")

# EN: Check whether the input folder exists.
# CN: 检查输入文件夹是否存在。
# JP: 入力フォルダが存在するかどうかを確認する。
if not os.path.exists(input_folder):
    print("Input folder does not exist:", input_folder)
    raise SystemExit

# EN: Create output folders if they do not already exist.
# CN: 如果输出文件夹不存在，则自动创建。
# JP: 出力フォルダが存在しない場合、自動的に作成する。
os.makedirs(with_portrait_folder, exist_ok=True)
os.makedirs(without_portrait_folder, exist_ok=True)

# EN: Load OpenCV's pre-trained Haar Cascade face detection model.
# CN: 加载 OpenCV 预先训练好的人脸检测模型。
# JP: OpenCV の事前学習済み Haar Cascade 顔検出モデルを読み込む。
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# EN: Prepare counters for the two image categories.
# CN: 准备两个图片分类的计数器。
# JP: 2つの画像分類のためのカウンターを準備する。
with_portrait_count = 0
without_portrait_count = 0

# EN: Define supported image file formats.
# CN: 定义程序支持的图片文件格式。
# JP: プログラムが対応する画像ファイル形式を定義する。
image_extensions = [".jpg", ".jpeg", ".png", ".bmp"]

# EN: Read all files in the input folder.
# CN: 读取输入文件夹中的所有文件。
# JP: 入力フォルダ内のすべてのファイルを読み込む。
for filename in os.listdir(input_folder):

    # EN: Skip files that are not image files.
    # CN: 跳过不是图片格式的文件。
    # JP: 画像形式ではないファイルをスキップする。
    if not any(filename.lower().endswith(ext) for ext in image_extensions):
        continue

    # EN: Get the full path of the image file.
    # CN: 获取图片文件的完整路径。
    # JP: 画像ファイルの完全なパスを取得する。
    image_path = os.path.join(input_folder, filename)

    # EN: Read the image using OpenCV.
    # CN: 使用 OpenCV 读取图片。
    # JP: OpenCV を用いて画像を読み込む。
    image = cv2.imread(image_path)

    # EN: If the image cannot be read, skip this file.
    # CN: 如果图片无法读取，则跳过该文件。
    # JP: 画像を読み込めない場合、そのファイルをスキップする。
    if image is None:
        print(f"Cannot read image: {filename}")
        continue

    # EN: Convert the color image into a grayscale image.
    # CN: 将彩色图片转换为灰度图像。
    # JP: カラー画像をグレースケール画像に変換する。
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # EN: Detect human faces in the grayscale image.
    # CN: 在灰度图像中检测人脸。
    # JP: グレースケール画像内の人の顔を検出する。
    faces = face_cascade.detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    # EN: If one or more faces are detected, classify the image as “with portrait”.
    # CN: 如果检测到一个或多个人脸，则分类为“有人像”。
    # JP: 1つ以上の顔が検出された場合、「人像あり」と分類する。
    if len(faces) > 0:
        output_path = os.path.join(with_portrait_folder, filename)
        shutil.copy(image_path, output_path)
        with_portrait_count += 1
        print(f"{filename}: with portrait")

    # EN: If no face is detected, classify the image as “without portrait”.
    # CN: 如果没有检测到人脸，则分类为“没有人像”。
    # JP: 顔が検出されない場合、「人像なし」と分類する。
    else:
        output_path = os.path.join(without_portrait_folder, filename)
        shutil.copy(image_path, output_path)
        without_portrait_count += 1
        print(f"{filename}: without portrait")

# EN: Print the classification results.
# CN: 输出图片分类结果。
# JP: 画像分類の結果を表示する。
print("\nClassification finished.")
print(f"Images with portrait: {with_portrait_count}")
print(f"Images without portrait: {without_portrait_count}")
print("With portrait folder:", with_portrait_folder)
print("Without portrait folder:", without_portrait_folder)

# EN: Visualize the classification result using a bar chart.
# CN: 使用柱状图可视化分类结果。
# JP: 棒グラフを用いて分類結果を可視化する。
labels = ["With portrait", "Without portrait"]
counts = [with_portrait_count, without_portrait_count]

plt.bar(labels, counts)
plt.xlabel("Image category")
plt.ylabel("Number of images")
plt.title("Image Classification Result")

# EN: Save the visualization result in the parent folder.
# CN: 将可视化结果保存在上一级文件夹中。
# JP: 可視化結果を親フォルダに保存する。
chart_path = os.path.join(base_folder, "classification_result.png")
plt.savefig(chart_path)

# EN: Show the bar chart.
# CN: 显示柱状图。
# JP: 棒グラフを表示する。
plt.show()