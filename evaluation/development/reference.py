"""Authored source content and reading order, independent of the rendering backend."""

import re


def text_block(key, text):
    return {"block_id": key, "text": text}


def row_block(key, cells):
    return {"block_id": key, "text": "\t".join(cells), "cells": list(cells)}


def prose(template, r):
    place, item, amount = r["place"], r["item"], r["amount"]
    if template == "handover_letter":
        return [("Room handover", [
            text_block("salutation", "Dear room steward,"),
            text_block("delivery", f"The {item} have arrived at {place}. We set them along the inside wall and left a clear passage of {amount} beside the door."),
            text_block("collection", f"The receiving steward will call at {r['time']}. Please quote {r['code']} when you sign the copy kept with the room ledger."),
            text_block("closing", f"With thanks, the dispatch team at {r['issuer']}."),
        ])]
    return [
        ("Temporary room closure", [
            text_block("notice", f"The {place} will close at {r['time']} on {r['date']} while the stewards move the {item}. Items already set aside for collection will remain available at the front counter."),
            text_block("access", f"The side passage must retain a clearance of {amount}. Please keep bags, folding chairs and book boxes inside the marked storage area. The passage is the only route to the copy desk during the move."),
            text_block("collection", f"Visitors collecting a reserved item should give the counter steward reference {r['code']}. The reference covers this closure only. Reservations for the other rooms keep their original collection dates."),
        ]),
        ("Reopening instructions", [
            text_block("check", f"Before unlocking the {place}, walk from the door to the copy desk and measure the clear passage again. Record the narrowest point beside the original {amount} clearance entry."),
            text_block("record", f"Inspect the {item} for loose fittings. If a fitting shifts, leave the room closed and attach a note to record {r['code']}. Write the item location in full so the evening steward can find it."),
            text_block("finish", "Once the passage and fittings have been checked, return the key to the front counter. The counter steward will enter the actual opening time in the room ledger and remove the closure notice."),
        ]),
    ]


def fields(template, r):
    if template == "intake_form":
        title, labels = "Sample intake record", ["Sample identifier", "Collection site", "Material", "Received mass", "Balance offset"]
        note = "Keep the signed balance offset with the original mass reading. File this record with the receiving copy."
    else:
        title, labels = "Material release slip", ["Release identifier", "Receiving depot", "Released material", "Issue mass", "Scale correction"]
        note = "The receiving clerk retains this slip. Copy the sign of the scale correction into the release ledger."
    values = [r[key] for key in ("code", "place", "item", "amount", "offset")]
    rows = [row_block(f"field_{i}", pair) for i, pair in enumerate(zip(labels, values), 1)]
    return [(title, [*rows, text_block("note", note)])]


def columns(template, r):
    place, item, amount = r["place"], r["item"], r["amount"]
    if template == "field_bulletin":
        return [("Notes from the reach", [
            text_block("left_title", "Morning survey"),
            text_block("left_1", f"The field party reached {place} at {r['time']}. The first pair of {item} stood beside the shallow channel, where the bank had dried overnight."),
            text_block("left_2", f"The measured gap between the markers was {amount}. A second observer repeated the measurement from the upstream edge and entered it on the field sheet."),
            text_block("right_title", "Return visit"),
            text_block("right_1", f"Use reference {r['code']} for the return walk. The route starts at the eastern gate and follows the raised path to the bend."),
            text_block("right_2", "Leave the lower markers in place. Compare their shadows with the pencil sketch before moving the upper pair. The two groups are easy to confuse in flat light."),
        ])]
    return [("Workshop digest", [
        text_block("lead", f"The open session at {place} brought the cutting and finishing teams together for a short review."),
        text_block("left_title", "At the bench"),
        text_block("left_1", f"The team laid out the {item} at {r['time']}. They kept one piece at its original length of {amount} for comparison."),
        text_block("right_title", "From the ledger"),
        text_block("right_1", f"The signed sample is filed under {r['code']}. Its label follows the piece through trimming and the final inspection."),
    ])]


def table(template, r):
    if template == "dispatch_register":
        title = "Dispatch register"
        lead = f"The following parcels were set aside for {r['place']}. Mass is recorded per parcel before wrapping."
        headings = ["Parcel ID", "Contents", "Count", "Unit mass"]
        rows = r["rows"]
        note = "Count sealed parcels only. The unit mass excludes the outer crate and the return label."
    else:
        title = "Shelf stock count"
        lead = f"The stock below was counted at {r['place']}. Each item was weighed before it returned to the shelf."
        headings = ["Material", "Shelf tag", "Unit mass", "On hand"]
        rows = [[name, code, mass, count] for code, name, count, mass in r["rows"]]
        note = "The shelf tag identifies the storage position. Quantities refer to individual pieces."
    return [(title, [
        text_block("lead", lead), row_block("table_header", headings),
        *(row_block(f"row_{i}", cells) for i, cells in enumerate(rows, 1)),
        text_block("note", note),
    ])]


BUILDERS = {
    "single_column_prose": prose, "labeled_fields": fields,
    "multi_column_text": columns, "tables_with_text": table,
}


def sensitive_literals(r):
    literals = {r["code"]: "identifier", r["date"]: "date"}
    for key in ("amount", "offset", "time"):
        if key in r:
            literals[r[key]] = "time" if key == "time" else "quantity"
    for code, _, count, mass in r.get("rows", []):
        literals.update({code: "identifier", count: "count", mass: "quantity"})
    return literals


def sensitive_occurrences(page_id, blocks, literals):
    # Match whole authored values. A count must not match inside a decimal,
    # signed number, date, time or identifier. Allow trailing sentence punctuation.
    alternatives = "|".join(re.escape(value) for value in sorted(literals, key=len, reverse=True))
    pattern = re.compile(r"(?<![\w.+/:−-])(?:" + alternatives + r")(?![\w+/:−-]|\.\d)")
    occurrences = []
    for block in blocks:
        block_id = block["block_id"]
        if block_id == "folio":
            continue
        for match in pattern.finditer(block["text"]):
            value = match.group()
            occurrence = {
                "occurrence_id": f"{page_id}/{block_id}/{match.start()}",
                "kind": literals[value], "text": value, "block_id": block_id,
                "start": match.start(), "end": match.end(),
            }
            if "cells" in block:
                occurrence["cell_index"] = block["text"].count("\t", 0, match.start())
            occurrences.append(occurrence)
    return occurrences


def make_reference(spec, r, instance):
    layout, template = spec["layout"], spec["template"]
    literals = sensitive_literals(r)
    pages = []
    found = set()
    source_pages = BUILDERS[layout](template, r)
    for number, (title, body) in enumerate(source_pages, 1):
        page_id = f"{r['id']}-p{number:02}"
        blocks = [
            text_block("issuer", r["issuer"]), text_block("title", title),
            text_block("edition", f"{r['code']}  /  {r['date']}"), *body,
            text_block("folio", f"Page {number} of {len(source_pages)}"),
        ]
        text = "\n".join(block["text"] for block in blocks)
        occurrences = sensitive_occurrences(page_id, blocks, literals)
        found.update(occ["text"] for occ in occurrences)
        pages.append({
            "page_id": page_id, "page_number": number, "text": text, "blocks": blocks,
            "sensitive_tokens": occurrences,
        })
    if found != set(literals):
        raise ValueError(f"Source is missing declared sensitive text for {r['id']}")
    return {
        "schema_version": 2, "split": "development", "source_id": r["id"],
        "visible_document_id": r["code"],
        "layout_family": layout, "template_id": template, "instance": instance,
        "review_status": "pending_manual_review", "pages": pages,
    }
