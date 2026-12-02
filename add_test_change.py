import cv2

input_path = "output/after_test.tif"
output_path = "output/after_test_changed.png"

image = cv2.imread(input_path)

if image is None:
    raise Exception("Image load nahi hui")

# Artificial changed area
cv2.rectangle(
    image,
    (1000, 1000),
    (1500, 1500),
    (255, 255, 255),
    -1
)

cv2.imwrite(output_path, image)

print("Artificial change created:", output_path)