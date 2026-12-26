"""Experimental, offline reading of contrasting digits. Independent of the registered CNN arms."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


MODE = "visible_digits"
MIN_SCORE, MIN_MARGIN = .86, .005
MIN_SUPPORT, MIN_SPAN = 8, 1.0
FONT = Path(os.environ.get("WINDIR", "/nonexistent")) / "Fonts" / "impact.ttf"
SECOND_FONT = FONT.with_name("bahnschrift.ttf")


def _descriptor(ink, level=122):
    """Unit-length, mean-centred shape for normalized correlation, plus the original aspect."""
    x, y, w, h = cv2.boundingRect((ink > level).astype(np.uint8))
    if w * h < 4:
        return None
    shape = cv2.resize(ink[y:y+h, x:x+w], (18, 22), interpolation=cv2.INTER_AREA).astype(np.float32)
    shape = cv2.copyMakeBorder(shape, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0)
    shape = cv2.GaussianBlur(shape, (7, 7), 1.5)
    shape -= shape.mean()
    length = np.linalg.norm(shape)
    if length < 130:
        return None
    return shape.ravel() / length, w / h


@lru_cache(maxsize=1)
def _templates():
    """Use the existing local font only. Do not download or distribute font data."""
    font = ImageFont.truetype(str(FONT), 52)
    bank = []
    for number in range(1, 100):
        canvas = Image.new("L", (140, 90))
        ImageDraw.Draw(canvas).text((6, 5), str(number), fill=255, font=font)
        bank.append(_descriptor(np.asarray(canvas)))
    return np.stack([r[0] for r in bank]), np.array([r[1] for r in bank]), hashlib.sha256(FONT.read_bytes()).hexdigest()


def available():
    if not FONT.is_file():
        return False
    try:
        _templates()
    except (OSError, ImportError):
        return False
    return True


def _torso(crop):
    """Share the original fabric estimate across both optical checks."""
    h, w = crop.shape[:2]
    if h < 48 or w < 16 or w > 1.1*h:
        return None
    # The green channel has contrast on both white and bright yellow-green shirts.
    channel = crop[:round(.52*h), :, 1]
    fabric = int(np.percentile(channel[round(.18*h):round(.44*h), w//5:w-w//5], 85))
    return (channel, fabric) if fabric >= 150 else None


def _patch(crop, torso=None):
    """Look for dark marks within a bright upper torso. Sizes here are native video pixels."""
    h, w = crop.shape[:2]
    torso = torso or _torso(crop)
    if torso is None:
        return None
    channel, fabric = torso
    _, _, components, _ = cv2.connectedComponentsWithStats((channel <= fabric-52).astype(np.uint8))
    regions = []
    for x, y, width, height, area in components[1:]:
        if (x < 1 or x+width >= w-1 or not .245*h <= y+height/2 <= .395*h or y < .16*h or y+height > .47*h
                or not max(6, h*.075) <= height <= .205*h or not 2 <= width <= 1.32*height or area < .12*width*height):
            continue
        regions.append(tuple(map(int, (x, y, width, height))))
    if not regions:
        return None
    # Join adjacent digits only if they sit on the same line at a similar scale.
    x, y, width, height = max(regions, key=lambda r: r[2]*r[3])
    for u, v, rw, rh in regions:
        span = max(u+rw, x+width) - min(u, x)
        if (min(height, rh) >= .58*max(height, rh) and abs(v+rh/2-y-height/2) < .36*height
                and span < 1.45*max(height, rh) and max(u-x-width, x-u-rw) < .4*height):
            width, height = span, max(v+rh, y+height) - min(v, y)
            x, y = min(x, u), min(y, v)
    if height < 10 or width < .49*height or abs(x+width/2-w/2) > .22*h:
        return None
    pad = round(height*.16)
    if x < pad or x+width+pad > w or y < pad or y+height+pad > len(channel):
        return None
    patch = channel[y-pad:y+height+pad, x-pad:x+width+pad].astype(float)
    contrast = fabric - np.percentile(patch, 8)
    if contrast < 68:
        return None
    ink = np.clip((fabric-18-patch)/(contrast-18), 0, 1)**1.45
    # Keep only isolated marks. A crop edge, arm or neighbouring player can also look like a digit.
    if np.mean(np.concatenate((ink[0], ink[-1], ink[:, 0], ink[:, -1]))) > .21:
        return None
    ink[:pad] = ink[-pad:] = 0
    ink[:, :pad] = ink[:, -pad:] = 0
    # Render the isolated strokes on a padded canvas for tilt correction.
    scaled = cv2.resize((255*(1-ink)).astype(np.uint8), None, fx=64/height, fy=40/height, interpolation=cv2.INTER_CUBIC)
    sh, sw = scaled.shape
    left, top = (148-sw)//2, (96-sh)//2
    if min(left, top) < 0:
        return None
    canvas = np.zeros((96, 148), np.uint8)
    canvas[top:top+sh, left:left+sw] = 255-scaled
    return canvas


def match(ink):
    """Each crop casts at most one vote. Similarities and margins are not probabilities."""
    templates, aspects, _ = _templates()
    variants = []
    for angle in range(-20, 21, 5):
        transform = cv2.getRotationMatrix2D((74, 48), angle, 1)
        descriptor = _descriptor(cv2.warpAffine(ink, transform, (148, 96)))
        if descriptor is not None:
            variants.append(descriptor)
    if not variants:
        return None
    scores = cv2.gemm(np.stack([v[0] for v in variants]), templates, 1, None, 0, flags=cv2.GEMM_2_T)
    ratios = np.array([v[1] for v in variants])[:, None]
    scores -= .07*np.abs(np.log(ratios / (aspects*.68)))
    best = scores.max(axis=0)
    winner, runner_up = np.argsort(-best)[:2]
    margin = float(best[winner] - best[runner_up])
    if best[winner] < MIN_SCORE or margin < MIN_MARGIN:
        return None
    return int(winner)+1, float(best[winner]), margin


@lru_cache(maxsize=1)
def _pair_templates(primary, secondary):
    """Two print weights and two gaps, blurred to approximate strokes only a few pixels wide."""
    bank = []
    for path in (primary, secondary):
        font = ImageFont.truetype(str(path), 56)
        glyphs = []
        for digit in range(10):
            canvas = Image.new("L", (76, 90))
            ImageDraw.Draw(canvas).text((6, 5), str(digit), font=font, fill=255)
            ink = np.asarray(canvas, dtype=np.float32) / 255
            columns = np.flatnonzero(ink.max(axis=0) > .4)
            glyphs.append(ink[:, columns[0]:columns[-1]+1])
        for gap in (3, 7):
            space = np.zeros((90, gap), np.float32)
            for number in range(1, 100):
                block = glyphs[number % 10]
                if number >= 10:
                    block = np.hstack((glyphs[number // 10], space, block))
                blurred = cv2.GaussianBlur(np.pad(block, 8), (0, 0), 3.5)
                bank.append(_descriptor(255 * (blurred / blurred.max()), level=.48*255))
    return np.stack([v[0] for v in bank]), np.array([v[1] for v in bank]), hashlib.sha256(secondary.read_bytes()).hexdigest()


def _pair_boxes(channel, fabric, h):
    """Look for neighbouring print or touching digits. Test each unique native box once."""
    w = channel.shape[1]
    found = set()
    # A single cutoff can lose a thin stroke or join it to a sleeve.
    for drop in range(35, 126, 10):
        binary = (channel <= fabric-drop).astype(np.uint8)
        stats = cv2.connectedComponentsWithStats(binary, connectivity=4)[2]
        regions = []
        for x, y, width, height, pixels in stats[1:].tolist():
            if (x < 1 or x+width >= w-1 or y < .15*h or y+height > .46*h
                    or not .24*h <= y+height/2 <= .385*h or not max(.078*h, 6) <= height <= .21*h
                    or width > 1.25*height or pixels < .14*width*height):
                continue
            regions.append((x, y, width, height))
        for x, y, width, height in regions:
            for u, v, dw, dh in regions:
                gap = max(u-x-width, x-u-dw)
                span = max(x+width, u+dw) - min(x, u)
                if (0 <= gap <= .35*height and min(height, dh) > .62*max(height, dh)
                        and abs(v+dh/2-y-height/2) < .32*height and span <= 1.32*max(height, dh)):
                    width, height = span, max(y+height, v+dh) - min(y, v)
                    x, y = min(u, x), min(v, y)
                    break
            box = (x, y, width, height)
            if box not in found and height >= 10 and width >= .48*height and abs(x+width/2-w/2) <= .18*h:
                found.add(box)
                yield box


def _separated(ink):
    """Require two distinct peaks and an intervening dip near both ends of the print."""
    x, y, w, h = cv2.boundingRect((ink >= .48).astype(np.uint8))
    if not w or not h:
        return False
    grid = cv2.resize(ink[y:y+h, x:x+w], (16, 16), interpolation=cv2.INTER_AREA)
    for band, minimum, ratio in ((grid[1:7], .35, .7), (grid[9:15], .45, .8)):
        columns = band.mean(axis=0)
        weaker_peak = min(columns[:7].max(), columns[9:].max())
        if weaker_peak <= minimum or columns[4:12].min() >= ratio*weaker_peak:
            return False
    return True


def _pair_patches(torso, height):
    channel, fabric = torso
    if channel.shape[1] > height:
        return
    for x, y, w, h in _pair_boxes(channel, fabric, height):
        patch = channel[y:y+h, x:x+w].astype(np.float32)
        contrast = fabric - np.percentile(patch, 6)
        if contrast < 68:
            continue
        edge = np.concatenate((channel[y-1, x:x+w], channel[y+h, x:x+w], channel[y:y+h, x-1], channel[y:y+h, x+w]))
        if edge.mean() < fabric - .45*contrast:
            continue
        # Compensate locally for weaker print without lifting a blank area to a full stroke.
        ink = np.clip((fabric-patch-14)/(contrast-14), 0, 1)**1.5
        peaks = cv2.dilate(ink.max(axis=0, keepdims=True), np.ones((1, 3), np.uint8))
        ink /= np.maximum(peaks, .6)
        scaled = cv2.resize(np.pad(ink, 3), None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        if _separated(scaled):
            yield scaled, hashlib.sha256(patch).digest()


def _soft_scores(patches, bank):
    """Score all native boxes, tilts and print variants together, indexed by number 1 to 99."""
    templates, aspects, _ = bank
    variants, keys = [], []
    for ink, key in patches:
        h, w = ink.shape
        for angle in range(-18, 19, 6):
            transform = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
            descriptor = _descriptor(255*cv2.warpAffine(ink, transform, (w, h)), level=.48*255)
            if descriptor is not None:
                variants.append(descriptor)
                keys.append(key)
    if not variants:
        return None, None
    scores = cv2.gemm(np.stack([v[0] for v in variants]), templates, 1, None, 0, flags=cv2.GEMM_2_T)
    ratios = np.array([v[1] for v in variants])[:, None]
    scores -= .09*np.abs(np.log(ratios / (aspects*.9)))
    return scores.reshape(len(variants), -1, 99).max(axis=1), keys


def _match_pair(patches, bank):
    """For a spatially separated pair, allow at most one vote for this observation."""
    scores, keys = _soft_scores(patches, bank)
    if scores is None:
        return None
    best = scores.max(axis=0)
    winner, runner = np.argsort(-best[9:])[:2] + 9
    margin = float(best[winner] - best[runner])
    if best[winner] < MIN_SCORE or margin < MIN_MARGIN:
        return None
    # The pair decision also needs independent support against all single-glyph alternatives.
    return keys[scores[:, winner].argmax()], dict(number=int(winner)+1, similarity=float(best[winner]),
                                                 margin=margin, single_margin=float(best[winner] - best[:9].max()))


def _single_alternative(ink, bank):
    """Undo the primary reader's horizontal stretch before checking for a single glyph."""
    restored = cv2.resize(ink, None, fx=40/64, fy=1, interpolation=cv2.INTER_AREA)
    scores, _ = _soft_scores([(restored.astype(np.float32) / 255, None)], bank)
    if scores is not None:
        best = scores.max(axis=0)
        top, second = np.argsort(-best)[:2]
        if top < 9 and best[top] >= MIN_SCORE and best[top] - best[second] >= MIN_MARGIN:
            return int(top)+1
    return None


def decide(votes, timestamps):
    """Require a clear majority and repeated support on both sides of a time gap."""
    counts = Counter(v["number"] for v in votes)
    winner, support = counts.most_common(1)[0] if counts else (None, 0)
    runner_up = counts.most_common(2)[1][1] if len(counts) > 1 else 0
    evidence = sorted((v for v in votes if v["number"] == winner), key=lambda v: v["frame"])
    if support < MIN_SUPPORT:
        reason = "too_few_matches"
    elif 2*support <= len(votes) or support < 2*runner_up:
        reason = "competing_numbers"
    elif timestamps[evidence[-2]["frame"]] - timestamps[evidence[1]["frame"]] < MIN_SPAN:
        reason = "single_burst"
    else:
        reason = None
    return dict(mode=MODE, frame_budget=MODE, status="abstain" if reason else "number",
                number=None if reason else winner, reason=reason, votes=len(votes), support=support,
                evidence_frames=[] if reason else [v["frame"] for v in evidence])


def suppress_conflicts(results, people):
    """Withhold both suggestions if concurrent tracks on the same team have the same number."""
    groups = defaultdict(list)
    for tid, result in results.items():
        team = people[tid]["team"]
        if team and result["status"] == "number":
            groups[team, result["number"]].append(tid)
    for ids in groups.values():
        for index, tid in enumerate(ids):
            for other in ids[:index]:
                if not set(people[tid]["frames"]).isdisjoint(people[other]["frames"]):
                    for key in (tid, other):
                        results[key].update(status="abstain", reason="team_conflict", number=None, evidence_frames=[])


def _pair_decision(votes, timestamps):
    result = decide(votes, timestamps)
    if result["status"] == "number":
        clear = sum(v["number"] == result["number"] and v["single_margin"] >= MIN_MARGIN for v in votes)
        result["clear_support"] = clear
        if clear < MIN_SUPPORT or 2*clear <= result["support"]:
            result.update(status="abstain", reason="ambiguous_single_digit", number=None, evidence_frames=[])
    return result


def _whole_decision(votes, timestamps):
    result = decide(votes, timestamps)
    if result["number"] is not None and result["number"] >= 10:
        singles = [dict(frame=v["frame"], number=v["single_alternative"]) for v in votes
                   if v["number"] == result["number"] and v.get("single_alternative")]
        conflict = decide(singles, timestamps)
        if conflict["number"] is not None and 2*conflict["support"] > result["support"]:
            result.update(status="abstain", reason="competing_numbers", number=None, evidence_frames=[])
    return result


class VisibleDigits:
    """Evaluate real observations only, retaining vote evidence without saving any crop images."""

    def __init__(self, people, timestamps, minimum_confidence):
        if not available():
            raise ValueError("The visible-digit reader requires an existing local Impact font.")
        self.people, self.timestamps = people, timestamps
        self.minimum_confidence = minimum_confidence
        self.votes, self.seen = defaultdict(list), defaultdict(set)
        self.examined, self.patches = Counter(), Counter()
        self.last_frame = {}
        self.pair_votes, self.pair_seen = defaultdict(list), defaultdict(set)
        self.pair_patches = Counter()
        try:
            self.pair_bank = _pair_templates(FONT, SECOND_FONT) if SECOND_FONT.is_file() else None
        except (OSError, ImportError):
            self.pair_bank = None

    def observe(self, tid, index, crop, confidence, clipped):
        if clipped or not confidence >= self.minimum_confidence or index <= self.last_frame.get(tid, -1):
            return
        self.last_frame[tid] = index
        self.examined[tid] += 1
        torso = _torso(crop)
        if torso is None:
            return
        if self.pair_bank is not None:
            patches = list(_pair_patches(torso, len(crop)))
            if patches:
                self.pair_patches[tid] += 1
                pair = _match_pair(patches, self.pair_bank)
                if pair and pair[0] not in self.pair_seen[tid]:
                    self.pair_seen[tid].add(pair[0])
                    self.pair_votes[tid].append(dict(frame=index, **pair[1]))
        ink = _patch(crop, torso)
        if ink is None:
            return
        self.patches[tid] += 1
        digest = hashlib.sha256(ink).digest()
        if digest in self.seen[tid]:
            return
        result = match(ink)
        if result:
            self.seen[tid].add(digest)
            number, score, margin = result
            vote = dict(frame=index, number=number, similarity=score, margin=margin)
            if number >= 10 and self.pair_bank is not None:
                alternative = _single_alternative(ink, self.pair_bank)
                if alternative is not None:
                    vote["single_alternative"] = alternative
            self.votes[tid].append(vote)

    def finish(self, records):
        results = {}
        for tid in self.people:
            primary = _whole_decision(self.votes[tid], self.timestamps)
            primary.update(matcher="whole", patches=self.patches[tid], vote_log=self.votes[tid])
            results[tid] = primary
            # Keep the two vote histories separate. A contested or single-burst primary
            # decision cannot be promoted by searching for a different interpretation.
            if self.pair_bank is not None and primary["reason"] == "too_few_matches":
                pair = _pair_decision(self.pair_votes[tid], self.timestamps)
                pair.update(matcher="separated_pair", patches=self.pair_patches[tid], vote_log=self.pair_votes[tid])
                if pair["status"] == "number":
                    results[tid] = pair
                records[str(tid)]["visible_digits_alternate"] = primary if results[tid] is pair else pair
        suppress_conflicts(results, self.people)
        for tid, reading in results.items():
            records[str(tid)][MODE] = dict(reading, frames_used=self.examined[tid])
        return dict(method="dark digits on bright shirts", version=2, font="Impact", font_sha256=_templates()[2],
                    pair_fallback=bool(self.pair_bank), secondary_font="Bahnschrift" if self.pair_bank else None,
                    secondary_font_sha256=self.pair_bank[2] if self.pair_bank else None,
                    min_similarity=MIN_SCORE, min_margin=MIN_MARGIN, min_support=MIN_SUPPORT, min_span_seconds=MIN_SPAN,
                    minimum_detector_confidence=self.minimum_confidence, experimental=True)
