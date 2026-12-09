
import pytesseract
from PIL import Image


def extractText(imagePath):
    image = Image.open(imagePath)
    print(image.format)
    text = pytesseract.image_to_string(image)

    return text

print(extractText("email2.png"))
