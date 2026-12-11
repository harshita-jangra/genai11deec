"""Generate a 3-page scanned (image-only) PDF: hostel_handbook_scanned.pdf."""

import io
from pathlib import Path
import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFont


PAGES = [
    {
        "header": "GREENFIELD COLLEGE | Hostel Handbook 2026-27",
        "footer": "Greenfield College Hostel Administration",
        "page_num": "Page 1 of 3",
        "heading": "Section 1: Rooms and Timings",
        "paragraphs": [
            (
                "Hostel gates close at 10:30 pm on weekdays and at 11:30 pm on Saturdays and Sundays. "
                "Students returning after closing time must sign the late-entry register at the security desk."
            ),
            (
                "Each room is shared by two students. Room changes are allowed only once per semester, "
                "through a request to the hostel warden. Guests may visit only in the common lounge, "
                "between 4 pm and 8 pm. Guests are not allowed inside student rooms at any time."
            ),
        ],
    },
    {
        "header": "GREENFIELD COLLEGE | Hostel Handbook 2026-27",
        "footer": "Greenfield College Hostel Administration",
        "page_num": "Page 2 of 3",
        "heading": "Section 2: Mess and Meals",
        "paragraphs": [
            (
                "Breakfast is served from 7:30 am to 9:30 am, lunch from 12:30 pm to 2:30 pm, "
                "and dinner from 7:30 pm to 9:30 pm. Students must carry their hostel ID card "
                "to enter the dining hall."
            ),
            (
                "Students going home or on leave for 5 or more consecutive days may apply for a "
                "mess rebate at the mess office at least 48 hours in advance. Approved rebates "
                "refund the daily meal charge for each full day of absence."
            ),
            (
                "Packed meals for early morning field trips or exams can be requested at the "
                "mess counter before 6:00 pm the previous evening."
            ),
        ],
    },
    {
        "header": "GREENFIELD COLLEGE | Hostel Handbook 2026-27",
        "footer": "Greenfield College Hostel Administration",
        "page_num": "Page 3 of 3",
        "heading": "Section 3: Rules and Safety",
        "paragraphs": [
            (
                "Electric kettles, heaters and induction cooktops are not allowed in rooms. "
                "They will be confiscated and a fine of Rs 1,000 will be charged."
            ),
            (
                "Quiet hours are observed from 11:00 pm to 6:00 am daily. Playing loud music or "
                "causing disturbance during quiet hours will result in a warning and repeated "
                "violations may lead to disciplinary action."
            ),
            (
                "For medical emergencies, contact the campus health center at extension 400 or "
                "the resident warden on duty. First-aid kits are available at the security desk "
                "on the ground floor."
            ),
        ],
    },
]


def get_font(size):
    font_paths = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in font_paths:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def wrap_text(draw, text, font, max_width):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        test = f"{current} {word}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def create_scanned_pdf(output_path):
    width, height = 1654, 2339  # A4 size at ~200 DPI
    margin = 140
    max_width = width - 2 * margin

    font_header = get_font(30)
    font_heading = get_font(42)
    font_body = get_font(34)
    font_footer = get_font(28)

    doc = fitz.open()

    for page in PAGES:
        img = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(img)

        # Header
        draw.text((margin, 100), page["header"], fill=(40, 40, 40), font=font_header)
        draw.line((margin, 155, width - margin, 155), fill=(180, 180, 180), width=2)

        # Body
        y = 220
        draw.text((margin, y), page["heading"], fill=(15, 15, 15), font=font_heading)
        y += 85

        for para in page["paragraphs"]:
            for line in wrap_text(draw, para, font_body, max_width):
                draw.text((margin, y), line, fill=(20, 20, 20), font=font_body)
                y += 52
            y += 45

        # Footer and page number
        draw.line((margin, height - 170, width - margin, height - 170), fill=(180, 180, 180), width=2)
        draw.text((margin, height - 140), page["footer"], fill=(90, 90, 90), font=font_footer)

        pn_box = draw.textbbox((0, 0), page["page_num"], font=font_footer)
        pn_width = pn_box[2] - pn_box[0]
        draw.text((width - margin - pn_width, height - 140), page["page_num"], fill=(90, 90, 90), font=font_footer)

        # Save image into PDF page (image-only, no text layer)
        img_bytes = io.BytesIO()
        img.save(img_bytes, format="PNG")

        pdf_page = doc.new_page(width=595, height=842)
        pdf_page.insert_image(pdf_page.rect, stream=img_bytes.getvalue())

    doc.save(output_path)
    doc.close()
    print(f"Created {output_path}")


if __name__ == "__main__":
    create_scanned_pdf(Path(__file__).parent / "hostel_handbook_scanned.pdf")
