import os
import random
import platform
import numpy as np
from tqdm import tqdm
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance

fontFiles = [
    "arial.ttf", "times.ttf", "cour.ttf", "georgia.ttf", "verdana.ttf",
    "tahoma.ttf", "trebuc.ttf", "impact.ttf", "comic.ttf", "lucon.ttf",
    "l_10646.ttf", "pala.ttf", "bookos.ttf", "GARA.TTF", "calibri.ttf",
    "Candara.ttf", "consola.ttf", "constan.ttf", "corbel.ttf", "segoeui.ttf",
    "segoepr.ttf", "segoesc.ttf", "GOTHIC.TTF", "ariblk.ttf", "arialn.ttf",
    "ARLRDBD.TTF", "Bahnschrift.ttf", "BKANT.TTF", "cambria.ttc",
    "Arial.ttf", "Times New Roman.ttf", "Courier New.ttf", "Georgia.ttf",
    "Verdana.ttf", "Tahoma.ttf", "Trebuchet MS.ttf", "Impact.ttf",
    "Comic Sans MS.ttf", "Lucida Console.ttf", "Palatino Linotype.ttf",
    "Book Antiqua.ttf", "Garamond.ttf", "Calibri.ttf", "Candara.ttf",
    "Consolas.ttf", "Constantia.ttf", "Corbel.ttf", "Segoe UI.ttf",
]

def getFontDirs():
    dirs = []
    localFonts = os.path.join(os.path.dirname(__file__), "fonts")
    if os.path.isdir(localFonts):
        dirs.append(localFonts)
    system = platform.system()
    if system == "Windows":
        dirs.append(os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts"))
    elif system == "Darwin":
        dirs.extend(["/Library/Fonts", "/System/Library/Fonts", os.path.expanduser("~/Library/Fonts")])
    else:
        dirs.extend([
            "/usr/share/fonts/truetype",
            "/usr/share/fonts",
            "/usr/local/share/fonts",
            os.path.expanduser("~/.fonts"),
        ])
    return [d for d in dirs if os.path.isdir(d)]

def resolveFontPath(fontFile):
    for fontsDir in getFontDirs():
        path = os.path.join(fontsDir, fontFile)
        if os.path.exists(path):
            return path
    return None

foundFonts = [f for f in fontFiles if resolveFontPath(f)]
missingFonts = [f for f in fontFiles if f not in foundFonts]

print(f"Total fonts listed: {len(fontFiles)}")
print(f"Fonts found: {len(foundFonts)}")
print(f"Fonts not found: {len(missingFonts)}")
if missingFonts:
    for mf in missingFonts:
        print(f"  - {mf}")

def loadFont(fontFile, size):
    fontPath = resolveFontPath(fontFile)
    if fontPath is None:
        return None
    randomIncrease = random.randint(-7, 15)
    try:
        return ImageFont.truetype(fontPath, size=int(size) + randomIncrease)
    except (IOError, OSError):
        return None

def addNoise(img):
    arr = np.array(img, dtype=np.int16)
    noise = np.random.randint(-10, 10, arr.shape, dtype=np.int16)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

def applyAugmentations(img):
    if random.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.8, 1.2)))
    if random.random() < 0.2:
        img = addNoise(img)
    return img

def addGradientBackground(width, height):
    color1 = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    color2 = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    img = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(img)
    for y in range(height):
        r = int(color1[0] + (color2[0] - color1[0]) * y / height)
        g = int(color1[1] + (color2[1] - color1[1]) * y / height)
        b = int(color1[2] + (color2[2] - color1[2]) * y / height)
        draw.line([(0, y), (width, y)], fill=(r, g, b), width=1)
    return img, color1, color2

def addColorJitter(img):
    if random.random() < 0.2:
        hsv = img.convert("HSV")
        h, s, v = hsv.split()
        h = h.point(lambda x: (x + random.randint(-10, 10)) % 256)
        s = ImageEnhance.Brightness(s).enhance(random.uniform(0.7, 1.3))
        v = ImageEnhance.Brightness(v).enhance(random.uniform(0.7, 1.3))
        img = Image.merge("HSV", (h, s, v)).convert("RGB")
    return img

def generateSample(digit, fontFile):
    randomSize = random.randint(48, 96)
    width, height = randomSize, randomSize

    useGradient = random.random() < 0.2
    if useGradient:
        img, bgColor1, bgColor2 = addGradientBackground(width, height)
        repColor = tuple((bgColor1[i] + bgColor2[i]) // 2 for i in range(3))
    else:
        bgColor = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        img = Image.new("RGB", (width, height), color=bgColor)
        repColor = bgColor

    if digit != 0:
        while True:
            textColor = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
            if sum((a - b) ** 2 for a, b in zip(repColor, textColor)) ** 0.5 >= 175:
                break

        font = loadFont(fontFile, (height * width) / (height + width))
        if font is None:
            return None

        draw = ImageDraw.Draw(img)
        bbox = draw.textbbox((0, 0), str(digit), font=font)
        cx = (width - (bbox[2] - bbox[0])) // 2 - bbox[0]
        cy = (height - (bbox[3] - bbox[1])) // 2 - bbox[1]

        maxOffsetX = int(width * 0.20)
        maxOffsetY = int(height * 0.20)
        x = cx + random.randint(-maxOffsetX, maxOffsetX)
        y = cy + random.randint(-maxOffsetY, maxOffsetY)

        draw.text((x, y), str(digit), fill=textColor, font=font)
        img = applyAugmentations(img)
        img = addColorJitter(img)

    return img

digits = list(range(10))
folderNames = {0: "E", **{d: str(d) for d in range(1, 10)}}
outputDir = "./path/to/your/data"

for folderName in folderNames.values():
    os.makedirs(os.path.join(outputDir, folderName), exist_ok=True)

sampleIndex = {d: 0 for d in digits}
total = len(foundFonts) * len(digits) * 300

with tqdm(total=total, unit="img") as pbar:
    for fontFile in foundFonts:
        for digit in digits:
            folderName = folderNames[digit]
            for _ in range(300):
                img = generateSample(digit, fontFile)
                if img is not None:
                    sampleIndex[digit] += 1
                    randomQuality = random.randint(70, 100)
                    savePath = os.path.join(outputDir, folderName, f"{sampleIndex[digit]}.jpg")
                    img.save(savePath, "JPEG", quality=randomQuality)
                pbar.update(1)