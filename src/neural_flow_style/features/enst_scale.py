"""Image-space measurements shared by ENST artwork sizing and Direct fitting."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


LOSS_PEAK_FRACTION = .1
LOSS_WIDTH_DEFINITION = 'Inclusive horizontal span above 10% of the source loss image peak, in VGG input pixels'


def motif_target(value, chain_index=None):
    """Resolve a numeric fraction or one measured chain in a saved physical render."""
    try:
        fraction = float(value)
    except (TypeError, ValueError):
        if not isinstance(value, (str, Path)):
            raise ValueError('Choose a positive motif fraction or a measure-motif report') from None
    else:
        if chain_index is not None:
            raise ValueError('--ruler-chain requires a measure-motif report')
        if not math.isfinite(fraction) or fraction <= 0:
            raise ValueError('Choose a finite positive motif fraction of the visible plume')
        return fraction, None

    raw = Path(value).read_bytes()
    report = json.loads(raw)
    try:
        chains = report['chains']
        h, w = report['resolution_hw']
        width = report['source_width_px']
        if (not isinstance(chains, list) or not chains or type(h) is not int or h <= 0 or type(w) is not int
                or type(width) is not int or not 0 < width <= w or report['normalization_peak_fraction'] != .05
                or report['source_width_at_peak_fractions_px']['0.05'] != width):
            raise ValueError('Choose a ruler with a marked chain and a positive measured source width')
        if chain_index is None:
            if len(chains) != 1:
                raise ValueError('Choose --ruler-chain INDEX for a report with multiple marked chains')
            chain_index = 0
        if type(chain_index) is not int or not 0 <= chain_index < len(chains):
            raise ValueError('The selected --ruler-chain index is outside the report')
        chain = chains[chain_index]
        points = chain['xy']
        if (not isinstance(points, list) or len(points) < 2 or
                any(len(point) != 2 or any(type(v) not in (int, float) for v in point)
                    or not (0 <= point[0] < w and 0 <= point[1] < h) for point in points)):
            raise ValueError('The measured tips must lie inside the rendered image')
        gaps = [math.dist(a, b) for a, b in zip(points, points[1:])]
        fractions = [gap / width for gap in gaps]
        for calculated, saved in ((gaps, chain['distance_px']), (fractions, chain['fraction_of_source_width'])):
            if (len(saved) != len(calculated) or
                    any(a <= 0 or type(b) not in (int, float) or not math.isclose(a, b, rel_tol=1e-12)
                        for a, b in zip(calculated, saved))):
                raise ValueError('The rendered motif intervals differ from the marks and source width')
        label = chain['field']
        source_hash = (report['source_density_sha256'] if 'source_density_sha256' in report else
                       report['fields']['source']['density_sha256'])
        fraction = median(fractions)
        reference = {'report_sha256': sha256(raw).hexdigest(), 'ruler_sha256': report['ruler_sha256'],
                     'chain_index': chain_index, 'field': label, 'frame': report['frame'], 'view': report['view'],
                     'resolution_hw': [h, w], 'source_width_px': width, 'normalization_peak_fraction': .05,
                     'source_density_sha256': source_hash,
                     'field_density_sha256': report['fields'][label]['density_sha256'],
                     'preview_report_sha256': report['preview_report_sha256'], 'xy': points, 'distance_px': gaps,
                     'fraction_of_source_width': fractions, 'median_fraction_of_source_width': fraction}
        if 'film_report_sha256' in report:
            reference['film_report_sha256'] = report['film_report_sha256']
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError('Select a measure-motif report with the original field, geometry and marks') from error
    return fraction, reference


def horizontal_span(mask):
    columns = mask.any(dim=0).nonzero().flatten()
    return int(columns[-1] - columns[0] + 1) if columns.numel() else 0


def loss_smoke_width(image):
    """Inclusive horizontal extent above 10% of this loss image's own peak."""
    return horizontal_span(image > LOSS_PEAK_FRACTION * image.max())


def motif_artwork_fraction(source_width, repeat_px, motif_fraction):
    """Convert one horizontal source-art repeat into a whole-art/plume width ratio."""
    if not 0 < repeat_px <= source_width:
        raise ValueError('Choose a finite positive horizontal motif repeat within the source artwork width')
    if not math.isfinite(motif_fraction) or motif_fraction <= 0:
        raise ValueError('Choose a finite positive motif fraction of the visible plume')
    return motif_fraction * source_width / repeat_px


def plume_artwork_long_edge(width, height, plume_width, artwork_fraction):
    wanted_width = artwork_fraction * plume_width
    wanted_edge = wanted_width * (max(height, width) / width)
    if not math.isfinite(wanted_edge) or wanted_width <= 0:
        raise ValueError('Choose a finite positive artwork width fraction of the visible plume')
    if round(wanted_width) < 32:
        raise ValueError('The requested artwork width is below the 32-pixel training minimum')
    return round(wanted_edge)


def resized_artwork_hw(width, height, long_edge):
    """Shape produced by the stock style loader after its per-axis minimum."""
    return [max(32, round(axis * long_edge / max(width, height))) for axis in (height, width)]


@dataclass(frozen=True)
class ArtworkRepeat:
    """Absolute x and y offsets between neighboring features in the original artwork."""
    dx: float
    dy: float

    @classmethod
    def parse(cls, value):
        parts = value.split(',') if isinstance(value, str) else (
            value if isinstance(value, (list, tuple)) else [value])
        if len(parts) not in (1, 2):
            raise ValueError('Use a horizontal repeat in pixels, or horizontal,vertical pixel offsets')
        dx = float(parts[0])
        dy = float(parts[1]) if len(parts) == 2 else 0.
        if not (math.isfinite(dx) and math.isfinite(dy) and dx >= 0 and dy >= 0 and max(dx, dy) > 0):
            raise ValueError('Choose finite nonnegative offsets with a positive repeat within the source artwork width and height')
        return cls(dx, dy)

    @classmethod
    def from_receipt(cls, receipt):
        """Prefer the measured vector; older and horizontal receipts store only its length."""
        if 'source_motif_offset_xy_px' in receipt:
            return cls.parse(receipt['source_motif_offset_xy_px'])
        if 'source_motif_repeat_px' in receipt:
            return cls.parse(receipt['source_motif_repeat_px'])
        return None

    def pixels(self, width, height, artwork_hw):
        h, w = artwork_hw
        return math.hypot(w * (self.dx / width), h * (self.dy / height))

    def long_edge(self, width, height, plume_width, fraction, *, closest=False):
        if self.dx > width or self.dy > height:
            raise ValueError('Motif offsets must fall within the source artwork width and height')
        if not self.dy and not closest:
            # Keep the original single-view horizontal sizing convention, including its rounding.
            return plume_artwork_long_edge(width, height, plume_width, motif_artwork_fraction(width, self.dx, fraction))
        if not math.isfinite(fraction) or fraction <= 0:
            raise ValueError('Choose a finite positive motif fraction of the visible plume')
        wanted = plume_width * fraction
        ideal = wanted * max(width, height) / math.hypot(self.dx, self.dy)
        if not math.isfinite(ideal):
            raise ValueError('Requested motif size must be finite')

        def pitch(edge):
            return self.pixels(width, height, resized_artwork_hw(width, height, edge))

        if wanted < pitch(32) and not math.isclose(wanted, pitch(32), rel_tol=1e-12):
            raise ValueError('The requested repeat is below the 32-pixel artwork minimum')
        # Rounding and the per-axis minimum can stretch a portrait or panorama.
        # Search actual loader shapes for the closest achievable repeat.
        lo, hi = 32, max(32, math.ceil(ideal))
        while pitch(hi) < wanted:
            hi *= 2
        while lo < hi:
            mid = (lo + hi) // 2
            if pitch(mid) < wanted:
                lo = mid + 1
            else:
                hi = mid
        candidates = (lo, max(32, lo - 1), max(32, round(ideal)))
        return min(candidates, key=lambda edge: (abs(pitch(edge) - wanted), abs(edge - ideal), edge))
