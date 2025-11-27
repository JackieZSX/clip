import os

from clip import test_model

def main():
    image_paths = ["test_0_7.jpg", "test_1_2.jpg", "test_2_1.jpg", "test_3_0.jpg", "test_6_4.jpg",]
    for image_path in image_paths:
        predicted_label = test_model(os.path.join("./mnist_jpg",image_path))
        print(f"Predicted label for the image {image_path}: {predicted_label}")
if __name__ == "__main__":
    main()