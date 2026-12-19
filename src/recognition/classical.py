"""Pixel-only classical recognition for hands and playing cards."""

from dataclasses import dataclass

import cv2
import joblib
import numpy as np

from src.utils.dataset import MODELS

CARD_SIZE = (120, 168)
SIFT_CLUSTERS = 96


@dataclass
class ClassicalResult:
    label: str | None
    intermediate: np.ndarray
    box: np.ndarray | None = None


@dataclass
class GestureFeatureData:
    gradient: np.ndarray
    positions: np.ndarray
    descriptors: np.ndarray
    preview: np.ndarray


def shrink(image: np.ndarray, edge: int) -> np.ndarray:
    scale = min(1.0, edge / max(image.shape[:2]))
    if scale == 1.0:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def hog_descriptor(size: tuple[int, int], cell: int) -> cv2.HOGDescriptor:
    block_size = (2 * cell, 2 * cell)
    cell_size = (cell, cell)
    return cv2.HOGDescriptor(size, block_size, cell_size, cell_size, 9)


def normalize(vector: np.ndarray) -> np.ndarray:
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


class GestureFeatures:
    def __init__(self):
        self.contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.hog = hog_descriptor((96, 96), 12)
        self.silhouette_hog = hog_descriptor((128, 128), 8)
        self.sift = cv2.SIFT_create(nfeatures=180, contrastThreshold=0.025)

    def extract(self, image: np.ndarray) -> GestureFeatureData:
        small = shrink(image, 320)
        gray = self.contrast.apply(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        square = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
        # Preserve the grayscale descriptor when skin and background colors overlap.
        ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, (20, 132, 65), (255, 180, 132))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        silhouette = cv2.resize(mask, (128, 128), interpolation=cv2.INTER_AREA)
        gradient = np.concatenate(
            [
                normalize(self.hog.compute(square)),
                normalize(self.silhouette_hog.compute(silhouette)),
            ]
        )
        points, descriptors = self.sift.detectAndCompute(gray, None)
        positions = np.array([point.pt for point in points], np.float32).reshape(-1, 2)
        height, width = gray.shape
        positions /= np.array([width, height], np.float32)
        if descriptors is None:
            descriptors = np.empty((0, 128), np.float32)
        # RootSIFT reduces the influence of large histogram bins.
        descriptor_totals = descriptors.sum(axis=1, keepdims=True)
        rootsift = np.sqrt(descriptors / np.maximum(descriptor_totals, 1e-8))
        preview = np.hstack((gray, mask))
        return GestureFeatureData(gradient, positions, rootsift, preview)


def gesture_vector(features: GestureFeatureData, vocabulary) -> np.ndarray:
    if len(features.descriptors) == 0:
        empty_histograms = np.zeros(5 * SIFT_CLUSTERS, np.float32)
        return np.concatenate([features.gradient, empty_histograms])

    words = vocabulary.predict(features.descriptors)
    quadrants = np.minimum((features.positions * 2).astype(int), 1)
    column = quadrants[:, 0]
    row = quadrants[:, 1]
    region = column + 2 * row
    global_hist = np.bincount(words, minlength=SIFT_CLUSTERS)
    # Each quadrant gets a separate range of visual word bins.
    spatial_bins = words + SIFT_CLUSTERS * region
    spatial_hist = np.bincount(spatial_bins, minlength=4 * SIFT_CLUSTERS)
    return np.concatenate(
        [
            features.gradient,
            normalize(np.sqrt(global_hist)),
            normalize(np.sqrt(spatial_hist)),
        ]
    ).astype(np.float32)


def order_card(quad: np.ndarray) -> np.ndarray:
    """Return cyclic corners with a short edge first, leaving 180° ambiguity."""
    center = quad.mean(axis=0)
    angles = np.arctan2(quad[:, 1] - center[1], quad[:, 0] - center[0])
    ordered = quad[np.argsort(angles)]
    edges = np.linalg.norm(np.roll(ordered, -1, axis=0) - ordered, axis=1)
    if edges[0] + edges[2] > edges[1] + edges[3]:
        ordered = np.roll(ordered, -1, axis=0)
    return ordered.astype(np.float32)


def card_quad(image: np.ndarray) -> tuple[np.ndarray | None, np.ndarray]:
    """Find a bright, low-chroma quadrilateral using texture and intensity."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation, value = hsv[:, :, 1], hsv[:, :, 2]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    area = image.shape[0] * image.shape[1]
    # Stones and mortar can be as bright as the paper. Require a smooth
    # neighborhood first, then restore its outer edge and join small gaps.
    local_range = cv2.morphologyEx(value, cv2.MORPH_GRADIENT, kernel)
    paper = cv2.inRange(hsv, (0, 0, 70), (179, 8, 255))
    smooth = cv2.bitwise_and(paper, cv2.inRange(local_range, 0, 7))
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    smooth = cv2.dilate(smooth, kernel)
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    best_score = 0.0
    best_quad = None
    best_mask = smooth
    bright = cv2.inRange(hsv, (0, 0, 175), (179, 55, 255))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, kernel)
    for mask in (smooth, bright):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
            size = cv2.contourArea(contour)
            if size < 0.014 * area or size >= 0.97 * area:
                continue
            hull = cv2.convexHull(contour)
            perimeter = cv2.arcLength(hull, True)
            polygon = cv2.approxPolyDP(hull, 0.025 * perimeter, True)
            if len(polygon) == 4:
                quad = order_card(polygon.reshape(4, 2))
            else:
                quad = order_card(cv2.boxPoints(cv2.minAreaRect(hull)))
            box_area = cv2.contourArea(quad)
            sides = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
            ratio = (sides[0] + sides[2]) / max(sides[1] + sides[3], 1)
            if box_area == 0 or not 0.35 <= ratio <= 0.95:
                continue
            fill = min(size / box_area, 1.0)
            if fill < 0.63:
                continue
            inside = np.zeros(mask.shape, np.uint8)
            cv2.fillConvexPoly(inside, quad.astype(int), 255)
            light = cv2.mean(value, inside)[0] / 255
            chroma = cv2.mean(saturation, inside)[0] / 255
            aspect_score = 1 - abs(ratio - 0.71)
            score = (size / area) ** 0.24 * fill**3 * aspect_score * light * (1 - chroma)
            if score > best_score:
                best_score = score
                best_quad = quad
                best_mask = mask
    return best_quad, best_mask


class CardFeatures:
    def __init__(self):
        self.layout_hog = hog_descriptor((72, 104), 8)
        self.index_hog = hog_descriptor((32, 48), 8)

    def rectify(self, image: np.ndarray) -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None]:
        small = shrink(image, 560)
        corners, mask = card_quad(small)
        if corners is None:
            return None, mask, None
        width, height = CARD_SIZE
        target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        transform = cv2.getPerspectiveTransform(corners, target)
        card = cv2.warpPerspective(small, transform, CARD_SIZE, borderMode=cv2.BORDER_REPLICATE)
        scale = np.array([image.shape[1] / small.shape[1], image.shape[0] / small.shape[0]])
        return card, mask, (corners * scale).astype(np.int32)

    def oriented_vector(self, card: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
        light = max(float(np.percentile(gray[8:-8, 8:-8], 82)), 10)
        blue, green, red = cv2.split(card.astype(np.float32))
        # Both dark ink and bright red ink need to remain visible in the descriptor.
        darkness = (light - gray) / light
        red_excess = red - np.maximum(blue, green)
        ink = np.clip(np.maximum(darkness, red_excess / 140), 0, 1)
        layout = (ink[8:-8, 8:-8] * 255).astype(np.uint8)
        index = (ink[2:49, 1:32] * 255).astype(np.uint8)
        whole = self.layout_hog.compute(cv2.resize(layout, (72, 104), interpolation=cv2.INTER_AREA))
        corner = self.index_hog.compute(cv2.resize(index, (32, 48), interpolation=cv2.INTER_AREA))
        central = ink[13:-13, 28:-28]
        occupancy = cv2.resize(central, (8, 12), interpolation=cv2.INTER_AREA).ravel()
        red_ink = (red_excess > 25)[5:-5, 5:-5]
        dark_ink = (gray < light * 0.60)[5:-5, 5:-5]
        ink_pixels = np.count_nonzero(np.logical_or(red_ink, dark_ink))
        color = red_ink.sum() / max(ink_pixels, 1)
        return np.concatenate([normalize(whole), normalize(corner), occupancy / 3, [color]]).astype(
            np.float32
        )

    def vector(self, card: np.ndarray) -> np.ndarray:
        direct = self.oriented_vector(card)
        reverse = self.oriented_vector(cv2.rotate(card, cv2.ROTATE_180))
        return (direct + reverse) * 0.5


def card_label(bundle: dict, vector: np.ndarray) -> str:
    vector = vector.reshape(1, -1)
    if "classifier" in bundle:
        return str(bundle["classifier"].predict(vector)[0])
    rank = bundle["rank"].predict(vector)[0]
    suit = bundle["suit"].predict(vector)[0]
    return f"{rank}{suit}"


class ClassicalRecognizer:
    def __init__(self, task: str):
        path = MODELS / f"{task}-classical.joblib"
        if not path.is_file():
            raise FileNotFoundError(f"Bobot klasik belum tersedia: {path}")
        self.bundle = joblib.load(path)
        self.is_card = task == "playing-cards"
        if self.is_card:
            self.card_features = CardFeatures()
        else:
            self.gesture_features = GestureFeatures()

    def predict(self, image: np.ndarray) -> ClassicalResult:
        if self.is_card:
            card, mask, corners = self.card_features.rectify(image)
            if card is None:
                return ClassicalResult(None, mask)
            vector = self.card_features.vector(card)
            label = card_label(self.bundle, vector)
            return ClassicalResult(label, card, corners)

        raw_features = self.gesture_features.extract(image)
        vector = gesture_vector(raw_features, self.bundle["vocabulary"])
        label = self.bundle["classifier"].predict(vector.reshape(1, -1))[0]
        return ClassicalResult(str(label), raw_features.preview)
