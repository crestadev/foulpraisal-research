"""Five-frame jersey decision rules. All fitting operates on explicit caller-supplied tracks."""
from collections import Counter

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, softmax, xlogy
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

UNKNOWN = -1
ABSTAIN = -2
FEATURES = ("pooled_max", "normalized_entropy", "mean_frame_max", "winner_agreement",
            "mean_log_native_area", "mean_log_edge_energy")
RULES = ("historical", "unconditional", "quality_historical", "threshold_pair",
         "temperature_historical", "confidence_readability", "probe_readability", "probe_band")
GRID = tuple(i / 100 for i in range(0, 101, 5))


def plurality(winners):
    """Counter preserves first temporal occurrence when vote totals tie."""
    return Counter(map(int, winners)).most_common(1)[0][0]


def five_features(p, quality):
    q = p.mean(axis=0, dtype=np.float64)
    area = quality[:, 0].astype(float) * quality[:, 1]
    edge = quality[:, 2].astype(float)
    features = [q.max(), -xlogy(q, q).sum() / np.log(len(q)), p.max(axis=1).mean(),
                (p.argmax(axis=1) == q.argmax()).mean(), np.log(area).mean(),
                np.log(np.maximum(edge, 1e-12)).mean()]
    # Average tied ranks. The largest weight is at most twice the smallest.
    rank = (rankdata(area) + rankdata(edge)) / 2
    weights = 1 + (rank - 1) / max(1, len(rank) - 1)
    return q, np.array(features), np.average(p, axis=0, weights=weights)


def temperature(q, t):
    return softmax(np.log(np.maximum(q, 1e-30)) / t, axis=1)


def fit_temperature(q, y):
    known = y > 0
    q, y = q[known], y[known]
    def loss(t):
        adjusted = temperature(q, t)
        return -np.log(np.maximum(adjusted[np.arange(len(y)), y], 1e-30)).mean()
    result = minimize_scalar(loss, bounds=(.25, 8.), method="bounded", options={"xatol": 1e-8})
    return float(result.x)


def cutoffs(q, low, high):
    if not 0 <= low <= high <= 1:
        raise ValueError("Thresholds must satisfy 0 <= low <= high <= 1")
    winner = q.argmax(axis=1)
    confidence = q.max(axis=1)
    return np.where(confidence < low, UNKNOWN,
                    np.where((winner > 0) & (confidence >= high), winner, ABSTAIN))


def separate_decision(q, unreadable_score, low, high):
    winner = q.argmax(axis=1)
    return np.where(unreadable_score >= high, UNKNOWN,
                    np.where((unreadable_score < low) & (winner > 0), winner, ABSTAIN))


def metrics(y, pred):
    known = y > 0
    unknown = y == UNKNOWN
    answered = pred != ABSTAIN
    numeric = pred > 0
    correct = pred == y
    n = len(y)
    def fraction(mask, group):
        return float(mask[group].mean()) if group.any() else None
    return dict(n=n, correct=int(correct.sum()), accuracy=float(correct.mean()),
                issued=int(answered.sum()), numeric=int(numeric.sum()),
                explicit_unreadable=int((pred == UNKNOWN).sum()), abstentions=int((~answered).sum()),
                coverage=float(answered.mean()), known_numeric_coverage=fraction(numeric, known),
                known_correct=int(correct[known].sum()), unreadable_correct=int(correct[unknown].sum()),
                known_exact=fraction(correct, known), unreadable_recall=fraction(correct, unknown),
                selective_accuracy=fraction(correct, answered))


def preference(m):
    shortfall = sum(max(0., floor - m[key]) for key, floor in
                    (("coverage", .90), ("known_numeric_coverage", .85), ("unreadable_recall", .50)))
    return (round(shortfall, 12), -m["accuracy"])


def threshold_grid(q, y):
    for low in GRID:
        for high in GRID:
            if high >= low:
                yield low, high, metrics(y, cutoffs(q, low, high))


def fit_probe(x, unknown):
    scaler = StandardScaler().fit(x)
    lr = LogisticRegression(C=1., solver="lbfgs", max_iter=1000, tol=1e-9)
    lr.fit(scaler.transform(x), unknown)
    params = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                  coef=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]))
    score = probe_score(x, params)
    def criterion(t):
        balanced = ((score[unknown] >= t).mean() + (score[~unknown] < t).mean()) / 2
        return (-balanced, abs(t - .5), t)
    params["threshold"] = min((i / 100 for i in range(101)), key=criterion)
    return params


def probe_score(x, params):
    return expit(((x - params["mean"]) / params["scale"]) @ params["coef"] + params["intercept"])


def fit_rules(q, x, y):
    # For tied development scores prefer the pair nearest the historical policy.
    low, high, _ = min(threshold_grid(q, y),
                       key=lambda row: (*preference(row[2]), abs(row[0]-.35)+abs(row[1]-.60), row[0], row[1]))
    return dict(low=low, high=high, temperature=fit_temperature(q, y),
                confidence=fit_probe(x[:, :1], y == UNKNOWN), probe=fit_probe(x, y == UNKNOWN))


def decide(name, q, x, weighted, fit):
    if name == "historical":
        return cutoffs(q, .35, .60)
    if name == "unconditional":
        return cutoffs(q, 0., 0.)
    if name == "quality_historical":
        return cutoffs(weighted, .35, .60)
    if name == "threshold_pair":
        return cutoffs(q, fit["low"], fit["high"])
    if name == "temperature_historical":
        return cutoffs(temperature(q, fit["temperature"]), .35, .60)
    if name == "confidence_readability":
        model = fit["confidence"]
        return separate_decision(q, probe_score(x[:, :1], model), model["threshold"], model["threshold"])
    if name in ("probe_readability", "probe_band"):
        model = fit["probe"]
        low, high = (.4, .6) if name == "probe_band" else (model["threshold"], model["threshold"])
        return separate_decision(q, probe_score(x, model), low, high)
    raise ValueError(f"Unknown rule {name}")


def predict_frozen(spec, frame_probabilities, quality):
    """Consume the sampled chronological crops' 100 probabilities and quality measurements."""
    p = np.asarray(frame_probabilities, dtype=np.float64)
    features = np.asarray(quality, dtype=np.float64)
    if (p.ndim != 2 or not 1 <= len(p) <= 5 or p.shape[1] != 100 or features.shape != (len(p), 4)
            or not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(axis=1), 1., atol=1e-5)
            or not np.isfinite(features).all() or np.any(features[:, :2] <= 0) or np.any(features[:, 2:] < 0)):
        raise ValueError("Expected one to five normalized observations with finite image measurements")
    q, x, weighted = five_features(p, features)
    ans = int(decide(spec["rule"], q[None], x[None], weighted[None], spec["fit"])[0])
    return None if ans == ABSTAIN else ans
