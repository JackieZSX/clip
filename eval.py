from clip import test_model

def main():
    image_path = "./mnist_jpg/test_0_7.jpg"
    predicted_label = test_model(image_path)
    print(f"Predicted label for the image {image_path}: {predicted_label}")
if __name__ == "__main__":
    main()