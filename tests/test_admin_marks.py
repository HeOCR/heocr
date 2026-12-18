"""Scripted crop recognition on invented page geometry."""

from dataclasses import replace
from io import BytesIO
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import heocr
from heocr.contract import Block, Document, Line
from heocr.models import LINE_READER
from heocr.ocr.admin_marks import MAX_CROPS, nominate, review
from heocr.ocr.crnn import LineReading
from heocr.ocr.tesseract import OcrLine, OcrResult, OcrUnavailable, OcrWord
from tests.synth.contact_fields import mailbox
from tests.synth.scan_stops import stops


def source(text, y=10):
    x, words = 345, []
    for token in text.split():
        width = max(8, 7 * len(token))
        words.append(OcrWord(token, [x - width, y, x, y + 16], 98))
        x -= width + 6
    return OcrLine(text, [words[-1].bbox[0], y, words[0].bbox[2], y + 16], [98] * len(words), words=words)


def page_image(lines):
    image = Image.new("L", (380, 44 * len(lines) + 20), 255)
    draw = ImageDraw.Draw(image)
    for line in lines:
        for word in line.words:
            x0, y0, x1, y1 = word.bbox
            draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=0)
    return image


def crop_reply(words, *, move=0, confidence=99):
    x0 = min(word.bbox[0] for word in words)
    y0 = min(word.bbox[1] for word in words)
    origin = (x0 - 5 - move, y0 - 5 - move)
    local = [replace(word, confidence=confidence, bbox=[v - origin[i % 2] for i, v in enumerate(word.bbox)])
             for word in words]
    return OcrResult([OcrLine(" ".join(word.text for word in local), [0, 0, 100, 30], words=local)])


class AdminMarkRereadTest(unittest.TestCase):
    def test_local_batch_restores_clause_date_and_separator(self):
        cases = (
            ("7. לשלוח עותק למחסן", "לשלוח עותק למחסן", slice(2)),
            ("מועד מסירה 17.5.2038 במחסן הצפוני", "מועד מסירה 12.5.2038 במחסן הצפוני", slice(2, 3)),
            ("הערה: להדק מכסה לפני מסירה", "הערה להדק מכסה לפני מסירה", slice(2)),
            ("זכוכית / מתכת לאחסן במדף", "זכוכית מתכת לאחסן במדף", slice(3)),
        )
        sources = [source(printed, 10 + 44 * i) for i, (printed, _, _) in enumerate(cases)]
        lines = [Line(draft, original.bbox, number_boxes=[]) for (_, draft, _), original in zip(cases, sources, strict=True)]
        block = Block("text", "\n".join(line.text for line in lines), lines=lines, ocr={"engine": "crnn"})
        doc = Document("0" * 64, 1, "png", "fixture")
        engine = Mock()
        engine.recognize_line_batch.return_value = [
            crop_reply(original.words[piece]) for original, (_, _, piece) in zip(sources, cases, strict=True)
        ]
        image = page_image(sources)
        self.assertEqual(review(doc, engine, [block], dict(zip(map(id, lines), sources)), image, 1, 0), (4, 4))
        crops, dpi = engine.recognize_line_batch.call_args.args
        self.assertEqual(dpi, 72)
        self.assertEqual([line.text for line in lines], [printed for printed, _, _ in cases])
        self.assertEqual(block.text, "\n".join(line.text for line in lines))
        self.assertEqual({repair["rule"] for repair in block.repairs}, {"ocr_admin_marks"})
        self.assertEqual(sum(repair["count"] for repair in block.repairs), len(cases))
        self.assertEqual(lines[1].to_dict()["number_boxes"][0]["text"], "17.5.2038")
        for crop, original, (_, _, piece) in zip(crops, sources, cases, strict=True):
            words = original.words[piece]
            self.assertEqual(crop.size, (words[0].bbox[2] - words[-1].bbox[0] + 10, 26))
            self.assertEqual(crop.histogram()[0], sum(16 * (w.bbox[2] - w.bbox[0]) for w in words))

    def test_domain_case_needs_the_whole_positioned_address(self):
        original, draft = mailbox()
        word = original.words[1]
        for reply, expected in (
            (crop_reply([word]), original.text),
            (crop_reply([replace(word, text="lab-8@ORCHARD.EXAMPLE")]), draft),
            (crop_reply([replace(word, text="Lab-8@OrCHArD.EXAMPLE")]), draft),
            (crop_reply([word], move=24), draft),
            (crop_reply([word], confidence=60), draft),
        ):
            with self.subTest(reply=reply):
                line = Line(draft, original.bbox)
                block = Block("text", draft, lines=[line], ocr={"engine": "crnn"})
                doc = Document("0" * 64, 1, "png", "fixture")
                engine = Mock()
                engine.recognize_line_batch.return_value = [reply]
                args = doc, engine, [block], {id(line): original}, page_image([original]), 1, 0
                changed = expected != draft
                self.assertEqual(review(*args), (int(changed), 0))
                self.assertEqual((line.text, block.text), (expected, expected))
                if changed:
                    self.assertEqual(block.repairs, [{"rule": "ocr_admin_marks", "from": "OrCHArD.EXAMPLE",
                                                      "to": "ORCHARD.EXAMPLE", "count": 1}])
                    self.assertEqual(review(*args), (0, 0))
                else:
                    self.assertEqual(block.repairs, [])
                engine.recognize_line_batch.assert_called_once()

    def test_domain_case_skips_ambiguous_or_protected_addresses(self):
        original, draft = mailbox()
        word = original.words[1]
        for text, words, boxes in (
            (draft.replace("Lab", "lab"), [word], None),
            (draft.replace("ArD", "ArT"), [word], None),
            (original.text.replace("EXAMPLE", "io"), [replace(word, text="Lab-8@ORCHARD.IO")], None),
            (draft.replace("OrCHArD.EXAMPLE", "orchard.example"), [word], None),
            (draft + " " + draft, [word], None),
            (draft.split()[1], [word], None),
            (draft, [word, word], None),
            (draft, [replace(word, confidence=45)], None),
            (draft, [replace(word, unconfirmed=True)], None),
            (draft, [replace(word, inserted=True)], None),
            (draft, [word], [{"start": 9, "end": 10}]),
        ):
            with self.subTest(text=text, words=words):
                line = Line(text, original.bbox, number_boxes=boxes)
                block = Block("text", text, lines=[line], ocr={"engine": "crnn"})
                page = replace(original, words=[original.words[0], *words, original.words[2]])
                engine = Mock()
                doc = Document("0" * 64, 1, "png", "fixture")
                self.assertEqual(review(doc, engine, [block], {id(line): page}, page_image([page]), 1, 0), (0, 0))
                engine.recognize_line_batch.assert_not_called()
                self.assertEqual((line.text, block.repairs), (text, []))

    def test_address_does_not_displace_existing_mark_checks(self):
        original, draft = mailbox()
        rows = [original] + [source("יעד: חדר צפוני", 10 + 44 * i) for i in range(1, MAX_CROPS + 1)]
        lines = [Line(draft, original.bbox)] + [Line("יעד חדר צפוני", row.bbox) for row in rows[1:]]
        block = Block("text", "\n".join(line.text for line in lines), lines=lines, ocr={"engine": "crnn"})
        doc = Document("0" * 64, 1, "png", "fixture")
        engine = Mock()
        engine.recognize_line_batch.return_value = [crop_reply(row.words[:2]) for row in rows[1:]]
        sources = dict(zip(map(id, lines), rows, strict=True))
        self.assertEqual(review(doc, engine, [block], sources, page_image(rows), 1, 0), (MAX_CROPS, MAX_CROPS))
        engine.recognize_line_batch.assert_called_once()
        self.assertEqual(len(engine.recognize_line_batch.call_args.args[0]), MAX_CROPS)
        self.assertEqual([line.text for line in lines], [draft] + [row.text for row in rows[1:]])

    def test_ambiguous_anchors_and_other_numbers_are_ineligible(self):
        for primary, kept in (
            ("7. למסור עותק", "8. למסור עותק"),
            ("7. למסור עותק", "לאסוף מסמך"),
            ("הנחה 19.4% היום", "הנחה 12.4% היום"),
            ("סכום −16.5 היום", "סכום −18.5 היום"),
            ("רכיב AX-15 לארכיון", "רכיב AX-16 לארכיון"),
            ("עדכון 31.2.2038 לעובדים", "עדכון 21.2.2038 לעובדים"),
            ("עדכון 14.3.2038 היום", "עדכון 24.3.2038 היום עדכון 24.3.2038 היום"),
            ("עדכון 14.3.2038 היום", "עדכון 19.5.2038 היום"),
            ("הערה: להדק מכסה", "הערה להדק מכסה הערה להדק מכסה"),
            ("7. לשלוח עותק: דחוף", "לשלוח עותק דחוף"),
        ):
            with self.subTest(primary=primary, kept=kept):
                self.assertIsNone(nominate(source(primary), kept))

    def test_no_edit_when_the_position_or_crop_reading_disagrees(self):
        original = source("סימון: לשימוש במעבדה")
        words = original.words[:2]
        replies = (
            crop_reply(words, move=25),
            crop_reply(words, confidence=40),
            crop_reply((replace(words[0], text="סימון."), words[1])),
            crop_reply((replace(words[0], unconfirmed=True), words[1])),
            OcrResult([]),
            OcrUnavailable("fixture"),
        )
        for reply in replies:
            with self.subTest(reply=reply):
                text = "סימון לשימוש במעבדה"
                line = Line(text, original.bbox)
                block = Block("text", text, lines=[line], ocr={"engine": "crnn"})
                doc = Document("0" * 64, 1, "png", "fixture")
                engine = Mock()
                if isinstance(reply, Exception):
                    engine.recognize_line_batch.side_effect = reply
                else:
                    engine.recognize_line_batch.return_value = [reply]
                self.assertEqual(review(doc, engine, [block], {id(line): original}, page_image([original]), 1, 0), (0, 0))
                engine.recognize_line_batch.assert_called_once()
                self.assertEqual((line.text, block.text, block.repairs), (text, text, []))

    def test_bare_margin_dot_needs_ink_and_matching_independent_digits(self):
        original = source("לשמור תיבה סגורה")
        marker = OcrWord(".6", [339, 10, 358, 26], 93)
        first, second = original.words[:2]
        # The page word box includes part of the marker. The reread locates them separately.
        localized = replace(first, bbox=[*first.bbox[:2], 337, first.bbox[3]])
        draft = ". לשמור תיבה סגורה"
        for ink, local, wanted in ((True, "6. לשמור תיבה", True),
                                   (True, "8. לשמור תיבה", False),
                                   (True, ".6 לשמור תיבה", False),
                                   (False, "6. לשמור תיבה", False)):
            with self.subTest(ink=ink, local=local):
                line = Line(draft, original.bbox)
                block = Block("text", draft, lines=[line], ocr={"engine": "crnn"})
                doc = Document("0" * 64, 1, "png", "fixture")
                doc._crnn = Mock()
                doc._crnn.read_many.return_value = [LineReading(local)]
                engine = Mock()
                engine.recognize_line_batch.return_value = [crop_reply([marker, localized, second])]
                image = page_image([original])
                if ink:
                    ImageDraw.Draw(image).rectangle((349, 10, 357, 25), fill=0)
                self.assertEqual(review(doc, engine, [block], {id(line): original}, image, 1, 0),
                                 (1, 1) if wanted else (0, 0))
                self.assertEqual(line.text, "6. לשמור תיבה סגורה" if wanted else draft)
                self.assertEqual(doc._crnn.read_many.called, ink)
                self.assertEqual(engine.recognize_line_batch.called, ink)

    def test_missing_marker_needs_an_aligned_list_and_two_crop_reads(self):
        for problem in (None, "blank", "repeated", "other margin", "other digit"):
            with self.subTest(problem=problem):
                preceding = source("6. למסור טפסים", 28)
                following = source("6. לסגור מגירה" if problem == "repeated" else "8. לסגור מגירה", 108)
                if problem == "other margin":
                    for word in following.words:
                        word.bbox = [v - (24 if i % 2 == 0 else 0) for i, v in enumerate(word.bbox)]
                bare = source("לאשר הזמנה 63", 68)
                for word in bare.words:
                    word.bbox = [v - (20 if i % 2 == 0 else 0) for i, v in enumerate(word.bbox)]
                rows = [preceding, bare, following]
                lines = [Line(row.text, row.bbox) for row in rows]
                kept = lines[1]
                digit_pos = kept.text.index("63")
                kept.number_boxes = [{"text": "63", "start": digit_pos, "end": digit_pos + 2,
                                      "bbox": bare.words[-1].bbox[:]}]
                block = Block("text", "\n".join(line.text for line in lines), lines=lines, ocr={"engine": "crnn"})
                doc = Document("0" * 64, 1, "png", "fixture")
                doc._crnn = Mock()
                digit = "4." if problem == "other digit" else "7."
                doc._crnn.read_many.return_value = [LineReading(digit + " לאשר הזמנה")]
                engine = Mock()
                marker = OcrWord("7.", [331, 68, 345, 84], 95)
                engine.recognize_line_batch.return_value = [crop_reply([marker, *bare.words[:2]])]
                image = page_image(rows)
                if problem != "blank":
                    ImageDraw.Draw(image).rectangle((332, 68, 344, 83), fill=0)
                wanted = problem is None
                self.assertEqual(review(doc, engine, [block], dict(zip(map(id, lines), rows)), image, 1, 0),
                                 (1, 2) if wanted else (0, 0))
                self.assertEqual(kept.text, ("7. " if wanted else "") + bare.text)
                self.assertEqual(kept.to_dict()["number_boxes"][0]["start"], digit_pos + (3 if wanted else 0))
                self.assertEqual(engine.recognize_line_batch.called, problem in (None, "other digit"))
                self.assertEqual(bool(block.repairs), wanted)

    def test_extract_caps_crop_batch_and_honors_repairs_setting(self):
        raw = "הוראה להמתין ליד החלון"
        printed = "הוראה: להמתין ליד החלון"
        for apply in (True, False):
            with self.subTest(repairs=apply):
                rows = [source(printed, 10 + i * 44) for i in range(MAX_CROPS + 2)]
                buf = BytesIO()
                page_image(rows).save(buf, "PNG", dpi=(192, 192))
                engine = Mock(lang="heocr_modern_measured", route=None, version="fixture", psm=3)
                engine.recognize.return_value = OcrResult(rows)
                engine.recognize_line_batch.return_value = [crop_reply(row.words[:2]) for row in rows[:MAX_CROPS]]
                reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple(printed), version="fixture", settles_words=False)
                reader.read_many.return_value = [LineReading(raw)] * len(rows)
                with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                      patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
                      patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                      patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                    doc = heocr.extract(buf.getvalue(), repairs=apply, check_numbers=False,
                                        ocr_try_turns=False, ocr_recover_lines=False)
                self.assertEqual(doc.text.count(printed), MAX_CROPS if apply else 0)
                self.assertEqual(doc.text.count(raw), len(rows) - (MAX_CROPS if apply else 0))
                self.assertEqual(heocr.validate(doc.to_dict()), [])
                if apply:
                    engine.recognize_line_batch.assert_called_once()
                    self.assertEqual(len(engine.recognize_line_batch.call_args.args[0]), MAX_CROPS)
                else:
                    engine.recognize_line_batch.assert_not_called()


class PrintedStopTest(unittest.TestCase):
    def _review(self, page, rows, *, vote=None, move=0, confidence=98, draft=None, guide=True):
        doc = Document("0" * 64, 1, "png", "fixture")
        lines = [Line(row.text, row.bbox) for row in rows]
        if len(rows) == 1:
            lines[0].text = rows[0].text[:-1] + ","
        if draft is not None:
            lines[0].text = draft
        block = Block("text", "\n".join(line.text for line in lines), lines=lines, ocr={"engine": "crnn"})
        engine = Mock()
        words = list(rows[0].words)
        if vote is not None:
            words[-1] = replace(words[-1], text=vote)
        engine.recognize_line_batch.return_value = [crop_reply(words, move=move, confidence=confidence)]
        sources = dict(zip(map(id, lines), rows))
        blocks = [block]
        if len(rows) > 1 and guide:
            prior = source("23. תכולת המדף", y=5)
            for word in prior.words:
                word.bbox[0] -= 64
                word.bbox[2] -= 64
            prior.bbox = [prior.words[-1].bbox[0], 5, prior.words[0].bbox[2], 21]
            heading = Line(prior.text, prior.bbox)
            sources[id(heading)] = prior
            blocks.insert(0, Block("text", prior.text, lines=[heading], ocr={"engine": "crnn"}))
        result = review(doc, engine, blocks, sources, page, 1, 0)
        return result, block, engine

    def test_number_stop_needs_the_same_digits_and_the_same_position(self):
        for vote in ("24.", ".24"):
            result, block, engine = self._review(*stops(marker=True), vote=vote)
            self.assertEqual(result, (1, 1))
            self.assertEqual(block.text, "24.\nאריזה סגורה")
            self.assertEqual(block.repairs, [{"rule": "ocr_admin_marks", "from": "", "to": ".", "count": 1}])
            engine.recognize_line_batch.assert_called_once()
        for options in (dict(vote="42."), dict(vote="24"), dict(vote=".24", move=40),
                        dict(vote="24.", confidence=42)):
            result, block, _ = self._review(*stops(marker=True), **options)
            self.assertEqual(result, (0, 0))
            self.assertEqual(block.lines[0].text, "24")

    def test_leading_decimal_outside_a_numbered_list_stays_untouched(self):
        result, _, engine = self._review(*stops(marker=True), vote=".24", guide=False)
        self.assertEqual(result, (0, 0))
        engine.recognize_line_batch.assert_not_called()

    def test_number_above_the_text_or_an_unconfirmed_anchor_is_not_a_clause(self):
        for reason in ("different row", "another column", "unconfirmed"):
            page, rows = stops(marker=True)
            anchor = rows[1].words[0]
            if reason == "different row":
                anchor.bbox = [204, 70, 246, 86]
            elif reason == "another column":
                anchor.bbox = [90, 30, 132, 46]
            else:
                anchor.unconfirmed = True
            result, _, engine = self._review(page, rows, vote=".24")
            self.assertEqual(result, (0, 0))
            engine.recognize_line_batch.assert_not_called()

    def test_final_comma_correction_requires_a_matching_crop(self):
        result, block, _ = self._review(*stops())
        self.assertEqual(result, (1, 0))
        self.assertEqual(block.text, "אריזה סגורה.")
        self.assertEqual(block.repairs, [{"rule": "ocr_admin_marks", "from": ",", "to": ".", "count": 1}])
        for options in (dict(vote="סגורה,"), dict(draft="אריזה קטנה,"), dict(draft="תיבה סגורה,")):
            result, block, _ = self._review(*stops(), **options)
            self.assertEqual(result, (0, 0))
            self.assertFalse(block.repairs)

    def test_existing_crop_requests_keep_priority_at_the_limit(self):
        page, rows = stops()
        label = Line("אריזה סגורה,", rows[0].bbox)
        original = source("הערה: לבדוק מסירה", 110)
        lines = [Line("הערה לבדוק מסירה", original.bbox) for _ in range(MAX_CROPS)]
        blocks = [Block("text", label.text, ocr={"engine": "crnn"}, lines=[label]),
                  Block("text", "\n".join(line.text for line in lines), ocr={"engine": "crnn"}, lines=lines)]
        sources = {id(line): original for line in lines}
        sources[id(label)] = rows[0]
        engine = Mock()
        engine.recognize_line_batch.return_value = [crop_reply(original.words[:2]) for _ in lines]
        result = review(Document("0" * 64, 1, "png", "fixture"), engine, blocks, sources, page, 1, 0)
        engine.recognize_line_batch.assert_called_once()
        self.assertEqual(len(engine.recognize_line_batch.call_args.args[0]), MAX_CROPS)
        self.assertEqual(result, (MAX_CROPS, MAX_CROPS))
        self.assertEqual(label.text, "אריזה סגורה,")

    def test_no_probe_without_ink_or_for_a_tail_below_the_box(self):
        for marker in (True, False):
            for dot in (None, (0, 8, 3, 11), (0, 12, 0, 12), (0, 12, 3, 19), (0, 12, 8, 15)):
                with self.subTest(marker=marker, dot=dot):
                    result, _, engine = self._review(*stops(marker=marker, dot=dot), vote=".24" if marker else None)
                    self.assertEqual(result, (0, 0))
                    engine.recognize_line_batch.assert_not_called()

    def test_scan_reports_the_terminal_edit_only_with_repairs_enabled(self):
        for enabled in (True, False):
            page, rows = stops()
            draft = "אריזה סגורה,"
            data = BytesIO()
            page.save(data, "PNG", dpi=(192, 192))
            engine = Mock(lang="heocr_modern_measured", route=None, version="fixture", psm=3)
            engine.recognize.return_value = OcrResult(rows)
            engine.recognize_line_batch.return_value = [crop_reply(rows[0].words)]
            reader = Mock(sha256=LINE_READER.sha256, alphabet=tuple(draft + "."), version="fixture", settles_words=False)
            reader.read_many.return_value = [LineReading(draft)]
            with (patch("heocr.pdf.reader.engine_for", return_value=engine),
                  patch("heocr.ocr.crnn.line_reader_for", return_value=reader),
                  patch("heocr.pdf.reader._taken_by_camera", return_value=False),
                  patch("heocr.pdf.reader.short_for_ink", return_value=(False, 0))):
                doc = heocr.extract(data.getvalue(), repairs=enabled, check_numbers=False,
                                    ocr_try_turns=False, ocr_recover_lines=False)
            self.assertEqual(doc.text.strip(), rows[0].text if enabled else draft)
            self.assertEqual(doc.pages[0].signals.get("ocr_admin_marks", 0), int(enabled))
            self.assertEqual(engine.recognize_line_batch.call_count, int(enabled))
            self.assertEqual(heocr.validate(doc.to_dict()), [])
