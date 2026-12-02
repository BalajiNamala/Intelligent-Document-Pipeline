"""Column reordering rules for the isolated experiment."""

from statistics import median

from document_pipeline.spatial import lines, words


def split_rows(groups, gutter, minimum_gap):
    rows = []
    for line in groups:
        left = [s for s in line if s.box[2] <= gutter]
        right = [s for s in line if s.box[0] >= gutter]
        if min(len(left), len(right)) >= 2 and len(left)+len(right) == len(line):
            if min(s.box[0] for s in right)-max(s.box[2] for s in left) >= minimum_gap:
                rows.append((left, right))
                continue
        rows.append(None)
    return rows


def flows_like_prose(raw, sides, gap):
    if sum(len(line) >= 4 for line in sides) < 2:
        return False
    # Unusually large internal gaps can represent repeated table-cell boundaries.
    internal_gaps = [any(b.box[0]-a.box[2] >= gap for a, b in zip(line, line[1:])) for line in sides]
    if sum(internal_gaps)*2 >= len(sides):
        return False
    return any(not words(raw, a).rstrip().endswith((".", "!", "?", ":", ";")) and
               raw[b[0].start].islower() for a, b in zip(sides, sides[1:]))


def column_order(raw, segments, gap_chars=2.5, min_rows=4):
    groups = lines(segments)
    if not groups:
        return segments, "no_text"
    char_width = median((s.box[2]-s.box[0])/max(1, s.end-s.start) for s in segments)
    minimum_gap = char_width*gap_chars
    # Test midpoint intervals between word edges. Any gutter within an interval
    # has exactly the same split, so equivalent proposals collapse to one.
    edges = sorted({.30, .70, *(x for s in segments for x in (s.box[0], s.box[2]) if .30 < x < .70)})
    proposals = {}
    for a, b in zip(edges, edges[1:]):
        parts = split_rows(groups, (a+b)/2, minimum_gap)
        run = []
        for index, row in enumerate([*parts, None]):
            if row:
                run.append(row)
                continue
            if len(run) >= min_rows:
                left, right = zip(*run, strict=True)
                if all(flows_like_prose(raw, side, minimum_gap) for side in (left, right)):
                    scope = groups[index-len(run):index]
                    # Ensure the region consists of successive, closely spaced body lines.
                    tops = [min(s.box[1] for s in line) for line in scope]
                    spacings = [v-u for u, v in zip(tops, tops[1:])]
                    typical = median(s.box[3]-s.box[1] for line in scope for s in line)
                    if all(0 < delta <= 2.5*typical for delta in spacings):
                        order = [s for line in groups[:index-len(run)] for s in line]
                        order += [s for side in (left, right) for line in side for s in line]
                        order += [s for line in groups[index:] for s in line]
                        proposals[tuple(s.id for s in order)] = order
            run = []
    if len(proposals) != 1:
        return segments, "ambiguous_gutter" if proposals else "no_supported_prose_columns"
    return next(iter(proposals.values())), "reordered_columns"
