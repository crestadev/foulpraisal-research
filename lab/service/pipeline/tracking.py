"""Lab association policy using Foulpraisal's ByteTrack state, Kalman filter and assignment solver.

Predict first in the previous view, transform to the current shot, then match. Weak observations
may continue an existing identity but cannot create one or change its appearance history.
"""
from __future__ import annotations

from collections import Counter, deque

import cv2
import numpy as np

from .camera import USABLE_STATES


class RoleVotes:
    """Resolve one role per identity while retaining the detector's individual labels."""

    def __init__(self, fps):
        self.second = max(1, round(fps))
        self.primary = Counter()
        self.labels = Counter()
        self.recent_refs = deque(maxlen=max(2, round(.25 * fps)))
        self.first_burst_end = None
        self.recurrent = False

    def observe(self, frame, label, strong):
        self.labels[label] += 1
        if not strong:
            return
        self.primary[label] += 1
        if label != "referee":
            return
        self.recent_refs.append(frame)
        if len(self.recent_refs) == self.recent_refs.maxlen and frame - self.recent_refs[0] < self.second / 2:
            if self.first_burst_end is None:
                self.first_burst_end = frame
            elif self.recent_refs[0] - self.first_burst_end >= self.second:
                self.recurrent = True

    def resolve(self):
        officials = self.primary["referee"]
        total = sum(self.primary.values())
        # Officials can spend long stretches labelled as outfield players. Require
        # repeated strong support across time before overriding a player majority.
        if 2 * officials > total:
            return "referee", "primary_majority"
        if (self.recurrent and officials >= self.second and 3 * officials >= total
                and not self.primary["goalkeeper"]):
            return "referee", "repeated_referee_support"
        if self.labels["goalkeeper"] > self.labels["player"]:
            return "goalkeeper", "player_role_vote"
        return "player", "player_role_vote"


def shirt_chroma(crop):
    """Central upper torso, with luminance removed. A weak cue when similar players cross."""
    h, w = crop.shape[:2]
    if h < 16 or w < 6:
        return None
    torso = crop[h//6:h//2, w//4:w-w//4]
    small = cv2.resize(torso, (6, 8), interpolation=cv2.INTER_AREA)
    return np.median(cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)[:, :, 1:], axis=(0, 1))


def _shirt_cost(tracks, candidates, allowed):
    """Penalise a mismatch only when a spatially plausible alternative has better support."""
    left = [i for i, t in enumerate(tracks) if len(t.shirts) >= 4]
    right = [j for j, d in enumerate(candidates) if d.shirt is not None]
    penalty = np.zeros(allowed.shape)
    if not left or not right:
        return penalty
    ix = np.ix_(left, right)
    histories = np.array([np.median(tracks[i].shirts, axis=0) for i in left])
    samples = np.array([candidates[j].shirt for j in right])
    distance = np.linalg.norm(histories[:, None] - samples, axis=2)
    # A lone candidate should not lose its track when lighting changes.
    valid = np.where(allowed[ix], distance, np.inf)
    best = np.minimum(valid.min(axis=0), valid.min(axis=1)[:, None])
    penalty[ix] = np.clip((distance - best - 6.) / 26., 0., 1.)
    return penalty


def _warp(track, matrix):
    """Transport the predicted centre, local scale, velocity and covariance into the new view."""
    xy = matrix @ np.array([*track.mean[:2], 1.])
    if abs(xy[2]) < 1e-8:
        return False
    centre = xy[:2] / xy[2]
    jac = (matrix[:2, :2] - np.outer(centre, matrix[2, :2])) / xy[2]
    sx, sy = np.linalg.norm(jac, axis=0)
    if not (0.5 <= sx <= 2 and 0.5 <= sy <= 2):
        return False
    transform = np.diag([1., 1., sx / sy, sy] * 2)
    transform[:2, :2] = transform[4:6, 4:6] = jac
    track.mean = transform @ track.mean
    track.mean[:2] = centre
    track.covariance = transform @ track.covariance @ transform.T
    return True


class _PatchTrail:
    """Follow an isolated, lost person's torso locally. This never emits a position."""

    def __init__(self, image, box):
        x, y, right, bottom = box
        self.height = bottom-y
        self.rx, self.ry = round(.30*(right-x)), round(.20*self.height)
        self.x, self.y = round((x+right)/2), round(y+.38*self.height)
        self.patch = self._crop(image)

    def _crop(self, image, dx=0, dy=0):
        a, b = self.rx+dx, self.ry+dy
        if min(self.rx, self.ry) < 3 or self.height < 24:
            return None
        if not (a < self.x < image.shape[1]-a-1 and b < self.y < image.shape[0]-b-1):
            return None
        return image[self.y-b:self.y+b+1, self.x-a:self.x+a+1].copy()

    def follow(self, image):
        dx, dy = round(.16*self.height), round(.10*self.height)
        window = self._crop(image, dx, dy)
        if self.patch is None or window is None or cv2.meanStdDev(self.patch)[1].max() < 15:
            return False
        scores = cv2.matchTemplate(window, self.patch, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (x, y) = cv2.minMaxLoc(scores)
        if peak < .80 or not (0 < x < 2*dx and 0 < y < 2*dy):
            return False
        self.x += x-dx
        self.y += y-dy
        self.patch = self._crop(image)
        return True

    def near(self, box):
        x, y, right, bottom = box
        h = bottom-y
        return (.75*self.height <= h <= 1.33*self.height
                and np.hypot(self.x-(x+right)/2, self.y-y-.38*h) <= .32*self.height)


class ByteTrackAssociator:
    """Two-stage association with a spatial veto independent of appearance similarity."""

    def __init__(self, frame_rate, w_iou=0.50, w_app=0.50, app_thresh=0.50):
        from .stages import GOALKEEPER, PLAYER, REFEREE, original_modules_on_path
        original_modules_on_path()
        from yolox.tracker.byte_tracker import STrack, KalmanFilter, matching

        self.kalman, self.matching = KalmanFilter(), matching
        self.player_roles = (PLAYER, GOALKEEPER)
        self.field_roles = (PLAYER, REFEREE)
        self.track_type = STrack
        self.frame, self.serial = 0, 0
        self.tracks = []
        self.shot = self.previous_h = None
        self.fps = frame_rate
        self.max_gap = max(1, round(frame_rate * 1.2))
        self.trail_limit = max(self.max_gap, round(5*frame_rate))
        self.dormant, self.shared, self.previous_shared = [], [], {}
        self.weak_limit = max(1, round(frame_rate * .24))
        self.w_app = w_app / (w_iou + w_app) if w_iou + w_app else 0.
        self.app_thresh = app_thresh
        self.provenance = dict(name="ByteTrack with camera compensation", policy="lab-2.11", frame_rate=frame_rate,
                               w_iou=w_iou, w_app=w_app, cosine_distance_limit=app_thresh,
                               shirt_chroma="median Cr/Cb for nearby alternatives" if self.w_app else None,
                               max_gap_frames=self.max_gap, weak_limit_frames=self.weak_limit,
                               visual_reconnect_limit_frames=self.trail_limit if self.w_app else None)

    def _predict(self, camera):
        shot = camera.get("segment", 0)
        fresh = self.shot != shot
        if fresh:
            self.tracks.clear()
            self.dormant.clear()
            self.previous_h = None
        self.shot = shot
        h = camera.get("h") if camera.get("state") in USABLE_STATES else None
        h = None if h is None else np.asarray(h, float).reshape(3, 3)
        # The Lab matrices map image coordinates to the reference frame of this shot.
        motion = np.linalg.solve(h, self.previous_h) if h is not None and self.previous_h is not None else None
        self.previous_h = h
        self.dormant.extend(t for t in self.tracks if self.frame-t.frame_id > self.max_gap and t.trail is not None)
        self.tracks = [t for t in self.tracks if self.frame - t.frame_id <= self.max_gap]
        for t in self.tracks:
            if self.frame - t.frame_id > 2:
                t.mean[4:] *= .88
        self.track_type.multi_predict(self.tracks)
        if motion is not None:
            self.tracks = [t for t in self.tracks if _warp(t, motion)]
        return fresh

    def _deduplicate(self, high, low):
        """For duplicate class predictions, preserve a clear, recent role match."""
        ordered = sorted(high, key=lambda d: -d.score) + sorted(low, key=lambda d: -d.score)
        if not ordered:
            return []
        rects = np.array([d.tlbr for d in ordered])
        overlap = self.matching.ious(rects, rects)
        recent = [t for t in self.tracks if t.is_activated and self.frame-t.frame_id <= 2
                  and self.frame-t.last_strong <= self.weak_limit]
        kept = []
        for j, d in enumerate(ordered):
            duplicates = [i for i in kept if overlap[i, j] > .85]
            if not duplicates:
                kept.append(j)
                continue
            if len(duplicates) != 1 or not recent:
                continue
            i = duplicates[0]
            if d.role == ordered[i].role or d.role in self.player_roles and ordered[i].role in self.player_roles:
                continue
            supported = self.matching.ious(np.array([t.tlbr for t in recent]), rects[[i, j]]).min(axis=1)
            owner = np.flatnonzero(supported >= .55)
            if len(owner) == 1 and recent[owner[0]].role == d.role:
                kept[kept.index(i)] = j
        return [ordered[j] for j in kept]

    def _role_continuity(self, candidates):
        """Allow a conflicting label only on an isolated continuation of one observed person."""
        if not self.w_app or not candidates or not self.tracks:
            return
        # Include pending tracks and weak alternatives in the ambiguity check, before
        # either assignment pass can remove a competing box.
        overlap = self.matching.ious(np.array([t.tlbr for t in self.tracks]),
                                     np.array([d.tlbr for d in candidates]))
        possible = overlap > .30
        isolated = (possible.sum(1)[:, None] == 1) & (possible.sum(0) == 1)
        for i, j in zip(*np.nonzero(isolated & (overlap >= .60))):
            t, d = self.tracks[i], candidates[j]
            if (t.role == d.role or t.role not in self.field_roles or d.role not in self.field_roles
                    or not t.is_activated or self.frame - t.frame_id > 3
                    or t.smooth_feat is None or len(t.shirts) < 4 or d.shirt is None
                    or any(t.track_id in pair for pair in self.previous_shared)):
                continue
            if np.linalg.norm(d.shirt - np.median(t.shirts, axis=0)) > 22:
                continue
            if d.curr_feat is None:
                # Only an immediately adjacent weak box, under the existing weak
                # recovery budget. It cannot teach a new role or appearance.
                if d.primary or self.frame - t.frame_id != 1 or overlap[i, j] < .70:
                    continue
            elif 1 - t.smooth_feat @ d.curr_feat > min(.25, self.app_thresh):
                continue
            d.role_owner = t.track_id

    def _shared_boxes(self, tracks, candidates, allowed, overlap, missed, cost, colour_cost, foot_error):
        """Two established tracks, a single plausible box and distinct kit histories."""
        recent = missed <= round(.6*self.fps)
        # An unresolved pair may remain merged beyond the normal entry window.
        # Both predictions still have to pass the spatial, role and appearance gates.
        if self.previous_shared:
            held = {tid for pair, withheld in self.previous_shared.items() if withheld for tid in pair}
            recent |= np.array([t.track_id in held for t in tracks])[:, None]
        close = allowed & (overlap >= .22) & recent
        for j in np.flatnonzero(close.sum(axis=0) == 2):
            d = candidates[j]
            pair = np.flatnonzero(close[:, j])
            if d.shirt is None or any(len(tracks[i].shirts) < 4 or close[i].sum() != 1 for i in pair):
                continue
            a, b = pair
            first, second = (np.median(tracks[i].shirts, axis=0) for i in pair)
            axis = second-first
            separation = axis @ axis
            if separation < 24**2:
                continue
            d.shared = sorted([tracks[a].track_id, tracks[b].track_id])
            prior = self.previous_shared.get(tuple(d.shared))
            if prior:
                # A changing crop of the same merged box cannot resolve ownership.
                # Leave both Kalman predictions running until separate evidence arrives.
                d.contested = True
                allowed[:, j] = False
                continue
            # How far is the observed colour along the line between the two histories?
            fraction = (d.shirt-first) @ axis / separation
            near, far = (a, b) if fraction < .5 else (b, a)
            if missed[near, 0] > 0 and missed[far, 0] == 0:
                # A merged box can contain one player's shirt above another's feet.
                # Ignore the colour penalty when ground contact clearly favours continuity.
                height = d.tlbr[3] - d.tlbr[1]
                current, returning = foot_error[far, j], foot_error[near, j]
                if current < .10*height and returning > max(.125*height, 2*current):
                    allowed[near, j] = False
                    cost[far, j] -= colour_cost[far, j]
                    continue
                if 0 < abs(fraction-.5) < .30:
                    # An uncertain handover cannot update either identity or start a new one.
                    d.contested = True
                    allowed[:, j] = False
                    continue
            cost[far, j] += self.w_app * min(1., abs(fraction-.5)*4.)
            if prior is False and missed[a, 0] != missed[b, 0]:
                # Never transfer one continuously shared detection between IDs.
                owner, other = sorted(pair, key=lambda i: missed[i, 0])
                if missed[owner, 0] or cost[owner, j] > cost[other, j]:
                    d.contested = True
                    allowed[:, j] = False

    def _crowded_matches(self, matches, missing):
        """Check for an unobserved rival after both assignment passes, including three-way encounters."""
        recent = [t for t in missing if t.is_activated and self.frame-t.frame_id <= 2]
        if not matches or not recent:
            return
        boxes = np.array([d.tlbr for _, d in matches])
        overlap = self.matching.ious(np.array([t.tlbr for t in recent]), boxes)
        for t, scores in zip(recent, overlap):
            # An unmatched prediction can explain at most one box. A separately
            # recovered neighbour has its own measurement and is excluded above.
            j = int(scores.argmax())
            owner, d = matches[j]
            if scores[j] < .40 or t.role != d.role or owner.role != d.role:
                continue
            d.shared = sorted(set(d.shared or ()) | {owner.track_id, t.track_id})
            d.isolated = False

    def _check_separation(self, matches):
        """Two overlapping boxes can briefly appear inside an ongoing contact."""
        if not self.previous_shared:
            return
        found = {t.track_id: d for t, d in matches}
        for pair in self.previous_shared:
            if len(pair) != 2 or not all(tid in found for tid in pair):
                continue
            a, b = (found[tid] for tid in pair)
            if any(d.shared and tuple(d.shared) != pair for d in (a, b)):
                continue
            # Use the same overlap limit as the comparison's isolated-link check.
            # Confidence that a person is present does not establish whose box it is.
            overlap = self.matching.ious(np.array([a.tlbr]), np.array([b.tlbr]))[0, 0]
            if overlap > .30:
                for d in (a, b):
                    d.isolated = False
                    self.shared.append((d.index, list(pair), False))

    def _reconnect(self, pending, observed):
        """Reclaim a dormant ID only after two detections confirm a new track."""
        links = []
        for old in self.dormant:
            if any(old.trail.near(d.tlbr) for _, d in observed):
                continue
            if sum(old.trail.near(d.tlbr) for _, d in pending) != 1:
                continue
            for new, d in pending:
                if (old.role != new.role or old.role != d.role or not old.trail.near(d.tlbr)
                        or new.smooth_feat is None or d.curr_feat is None or d.shirt is None):
                    continue
                distance = max(1 - old.smooth_feat @ f for f in (new.smooth_feat, d.curr_feat))
                if (distance <= min(.25, self.app_thresh)
                        and np.linalg.norm(d.shirt - np.median(old.shirts, axis=0)) <= 22):
                    links.append((old, new, d))
        # No greedy stitching between ambiguous returning identities.
        for old, new, d in links:
            if sum(a is old or b is new for a, b, _ in links) != 1:
                continue
            # Keep the new Kalman state. The old velocity is stale after a long gap.
            new.track_id = old.track_id
            d.reconnected = True
            self.dormant.remove(old)

    def _match(self, tracks, candidates, weak=False):
        if not tracks or not candidates:
            return [], tracks, candidates
        a = np.array([t.tlbr for t in tracks])
        b = np.array([d.tlbr for d in candidates])
        overlap = self.matching.ious(a, b)
        height = np.maximum(1., a[:, 3] - a[:, 1])[:, None]
        ratio = (b[:, 3] - b[:, 1]) / height
        ac, bc = (a[:, :2] + a[:, 2:]) / 2, (b[:, :2] + b[:, 2:]) / 2
        residual = np.linalg.norm(ac[:, None] - bc, axis=2)
        missed = np.array([self.frame - t.frame_id - 1 for t in tracks])[:, None]
        # Normalise by apparent player height and time since the last observation.
        radius = 5. + height * np.minimum(1.6, .16 + (5 + 2 * missed) / self.fps)
        allowed = (residual <= radius) & (ratio >= .57) & (ratio <= 1.75)
        # Goalkeeper versus outfield classification can oscillate for the same person.
        # Referee/player disagreements require independent evidence of continuity.
        roles = np.array([t.role for t in tracks])[:, None]
        detected = np.array([d.role for d in candidates])
        same = roles == detected
        player_pair = np.isin(roles, self.player_roles) & np.isin(detected, self.player_roles)
        supported = np.array([t.track_id for t in tracks])[:, None] == np.array([d.role_owner for d in candidates])
        allowed &= same | (player_pair & (overlap >= .30)) | supported
        spatial = .65 * (1 - overlap) + .35 * np.minimum(residual / radius, 1.)
        cost = spatial.copy()
        if weak:
            allowed &= (overlap >= .38) & (missed <= 1)
        elif self.w_app:
            # Missing descriptors provide no evidence of a match or a mismatch.
            left = [i for i, t in enumerate(tracks) if t.smooth_feat is not None]
            right = [i for i, d in enumerate(candidates) if d.curr_feat is not None]
            if left and right:
                ix = np.ix_(left, right)
                appearance = self.matching.embedding_distance([tracks[i] for i in left], [candidates[i] for i in right])
                allowed[ix] &= appearance <= self.app_thresh
                cost[ix] = (1 - self.w_app) * spatial[ix] + self.w_app * appearance
        if self.w_app:
            colour_cost = self.w_app * _shirt_cost(tracks, candidates, allowed)
            cost += colour_cost
            # Keep mixed crops from shifting the colour reference during an occlusion.
            for d, count in zip(candidates, allowed.sum(axis=0)):
                d.isolated = d.isolated and count == 1
        # Prefer a continuous observation over reviving a nearby, long-lost track.
        cost += np.minimum(.24, missed * .025) + .04 * ~same
        if self.w_app and not weak:
            foot_error = np.hypot(ac[:, None, 0] - bc[:, 0], a[:, None, 3] - b[:, 3])
            self._shared_boxes(tracks, candidates, allowed, overlap, missed, cost, colour_cost, foot_error)
        cost[~allowed] = 2.
        pairs, unmatched, unused = self.matching.linear_assignment(cost, thresh=.78)
        return ([(tracks[i], candidates[j]) for i, j in pairs],
                [tracks[i] for i in unmatched], [candidates[j] for j in unused])

    def update(self, boxes, scores, features, roles, strong, camera, *, image_width=None, shirts=None, image=None):
        """features is aligned with strong detections only. Return the exact matched row index."""
        self.frame += 1
        fresh = self._predict(camera)
        self.previous_shared = {} if fresh else {tuple(ids): held for _, ids, held in self.shared}
        self.shared = []
        can_follow = image is not None and self.previous_h is not None and self.w_app > 0
        self.dormant = [t for t in self.dormant if can_follow and self.frame-t.frame_id <= self.trail_limit
                        and t.trail.follow(image)]
        high, low = [], []
        if features is not None and len(features) != np.count_nonzero(strong):
            raise ValueError("Expected one descriptor per strong detection.")
        descriptors = iter(features if features is not None else [])
        for j, (box, score, role, primary) in enumerate(zip(boxes, scores, roles, strong, strict=True)):
            d = self.track_type(self.track_type.tlbr_to_tlwh(np.asarray(box, float)), float(score))
            d.role, d.index = int(role), j
            d.primary, d.role_owner = bool(primary), -1
            d.shirt = shirts[j] if shirts is not None else None
            d.isolated = True
            d.trail, d.shared, d.contested, d.reconnected = None, None, False, False
            d.shirts = deque(maxlen=15)
            if primary and d.shirt is not None:
                d.shirts.append(d.shirt)
            if primary:
                feat = next(descriptors, None)
                if feat is not None and np.linalg.norm(feat) > 1e-8:
                    d.update_feature(feat.copy())
                high.append(d)
            else:
                low.append(d)

        # Cross-class duplicates must not both update IDs for the same person.
        distinct = self._deduplicate(high, low)
        self._role_continuity(distinct)
        high = [d for d in distinct if strong[d.index]]
        low = [d for d in distinct if not strong[d.index]]
        matches, unmatched, unused = self._match([t for t in self.tracks if t.is_activated], high)
        unused = [d for d in unused if not d.contested]
        pending, _, unused = self._match([t for t in self.tracks if not t.is_activated], unused)
        recoverable = [t for t in unmatched if self.frame - t.last_strong <= self.weak_limit]
        recovered, _, _ = self._match(recoverable, low, weak=True)
        if unmatched:
            found = {t.track_id for t, _ in recovered}
            self._crowded_matches(matches, [t for t in unmatched if t.track_id not in found])
        self._check_separation(matches + recovered)
        if self.dormant:
            # Do not let a drifting patch shadow an already identified player.
            self.dormant = [old for old in self.dormant if not any(
                old.role == d.role and old.trail.near(d.tlbr) for _, d in matches + recovered)]
            if pending:
                self._reconnect(pending, matches + recovered)
        observations = []
        for t, d in matches + pending + recovered:
            # STrack.update otherwise learns the other player's descriptor in a crowd.
            feature = d.curr_feat
            if not d.isolated:
                d.curr_feat = None
            t.update(d, self.frame)
            d.curr_feat = feature
            t.trail = None
            if strong[d.index]:
                t.last_strong = self.frame
                t.role = d.role
                if d.shirt is not None and d.isolated:
                    t.shirts.append(d.shirt)
                    if can_follow and t.smooth_feat is not None and len(t.shirts) >= 8:
                        t.trail = _PatchTrail(image, t.tlbr)
            observations.append((t, d))
        self.tracks = [t for t in self.tracks if t.is_activated]
        for t in self.tracks:
            if t.frame_id != self.frame and t.trail is not None and not (can_follow and t.trail.follow(image)):
                t.trail = None
        for d in unused:
            # A sliver at the image edge can continue a track but cannot establish another identity.
            x, y, right, bottom = d.tlbr
            if (image_width and (x <= 2 or right >= image_width - 2) and right - x < .2 * (bottom - y)):
                continue
            d.activate(self.kalman, self.frame)
            self.serial += 1
            d.track_id = self.serial
            d.last_strong = self.frame
            d.is_activated = fresh
            self.tracks.append(d)
            if d.is_activated:
                observations.append((d, d))
        # A second measured box can disambiguate a contested primary detection.
        owners = {t.track_id: d.index for t, d in observations}
        for d in high:
            if d.shared and all(owners.get(tid, d.index) == d.index for tid in d.shared):
                if d.index not in owners.values() or any(tid in owners for tid in d.shared):
                    self.shared.append((d.index, d.shared, d.index not in owners.values()))
        result = []
        for t, d in observations:
            cosine = float(np.dot(d.curr_feat, t.smooth_feat)) if d.curr_feat is not None and t.smooth_feat is not None else None
            source = "reconnected" if d.reconnected else "primary" if strong[d.index] else "recovered"
            result.append(dict(track_id=int(t.track_id), xyxy=t.tlbr.tolist(), appearance_cosine=cosine,
                               detection=d.index, association=source))
        return sorted(result, key=lambda r: r["track_id"])
