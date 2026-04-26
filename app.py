from flask import Flask, request, jsonify, send_from_directory, send_file
from sentence_transformers import SentenceTransformer
import numpy as np
import json, os, datetime, io

# PDF generation
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                 Table, TableStyle, HRFlowable)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

app = Flask(__name__)
print("Loading AI model...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model loaded!")

# ── File paths ────────────────────────────────────────────────
HISTORY_FILE = "history.json"
DIARY_FILE   = "diary.json"

def _read(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def _write(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

# ── Vector DB ─────────────────────────────────────────────────
class EndeeVectorDB:
    def __init__(self):
        self.vectors  = []
        self.payloads = []

    def insert(self, items):
        for item in items:
            self.vectors.append(np.array(item["vector"]))
            self.payloads.append(item["payload"])
        print(f"✅ EndeeVectorDB: {len(self.vectors)} vectors stored")

    def search(self, query_vector, limit=3):
        q = np.array(query_vector)
        scores = [
            (float(np.dot(q, v) / (np.linalg.norm(q) * np.linalg.norm(v) + 1e-10)), i)
            for i, v in enumerate(self.vectors)
        ]
        scores.sort(reverse=True)
        return {"results": [
            {"score": round(s, 4), "payload": self.payloads[i]}
            for s, i in scores[:limit]
        ]}

endee = EndeeVectorDB()

# ── Tamil → English map ───────────────────────────────────────
TAMIL_MAP = {
    "காய்ச்சல்":"fever","இருமல்":"cough","தலைவலி":"headache",
    "உடல் வலி":"body pain","மூக்கு ஒழுகுதல்":"runny nose",
    "தொண்டை வலி":"sore throat","சோர்வு":"fatigue","குளிர்":"chills",
    "வியர்வை":"sweating","வயிற்று வலி":"stomach pain","குமட்டல்":"nausea",
    "வாந்தி":"vomiting","வயிற்றுப்போக்கு":"diarrhea","நெஞ்சு வலி":"chest pain",
    "மூச்சு திணறல்":"shortness of breath","கழுத்து விறைப்பு":"stiff neck",
    "ஒளி உணர்திறன்":"light sensitivity","தலைச்சுற்றல்":"dizziness",
    "தோல் அரிப்பு":"skin itching","தடிப்பு":"rash","வீக்கம்":"swelling",
    "கண் சிவத்தல்":"eye redness","மூட்டு வலி":"joint pain",
    "முதுகு வலி":"back pain","சிறுநீர் எரிச்சல்":"burning urination",
    "அடிக்கடி சிறுநீர்":"frequent urination","பசியின்மை":"loss of appetite",
    "மூச்சிரைப்பு":"wheezing","கை வலி":"arm pain","கால் வலி":"leg pain",
}

def translate_tamil(text):
    result = text
    for t, e in TAMIL_MAP.items():
        result = result.replace(t, e)
    return result

# ── Medical knowledge base ────────────────────────────────────
MEDICAL_DATA = [
    {"symptoms":"fever cough sore throat fatigue body ache","condition":"Flu / Influenza","condition_ta":"காய்ச்சல் / இன்ஃப்ளுயன்ஸா","severity":"Moderate","advice":"Rest, stay hydrated, take paracetamol. See doctor if fever exceeds 103°F or lasts more than 5 days.","advice_ta":"ஓய்வெடுங்கள். பாராசிட்டமால் எடுங்கள். காய்ச்சல் 103°F மீறினால் மருத்துவரை பாருங்கள்.","first_aid":["Rest and sleep","Drink warm fluids","Take paracetamol every 6 hrs","Gargle warm salt water","Steam inhalation"],"medicines":["Paracetamol (Dolo 650)","Cetirizine","Strepsils","Vicks VapoRub"],"doctor":"General Physician","specialist":"Infectious Disease Specialist","search_terms":"general physician near me"},
    {"symptoms":"fever cough breathing loss smell taste","condition":"COVID-19","condition_ta":"கோவிட்-19","severity":"Moderate-Severe","advice":"Isolate immediately and get tested. Monitor oxygen. Call doctor if O2 < 94%.","advice_ta":"உடனடியாக தனிமைப்படுத்திக் கொள்ளுங்கள். ஆக்சிஜன் 94% கீழே சென்றால் மருத்துவரை அழையுங்கள்.","first_aid":["Isolate in separate room","Monitor temperature","Check oxygen level","Drink warm fluids","Prone sleeping position"],"medicines":["Paracetamol","Vitamin C & Zinc","Doctor-prescribed antivirals"],"doctor":"General Physician","specialist":"Pulmonologist","search_terms":"COVID test hospital near me"},
    {"symptoms":"headache stiff neck light sensitivity vomiting rash fever","condition":"Meningitis (Possible)","condition_ta":"மூளை காய்ச்சல்","severity":"Severe","advice":"MEDICAL EMERGENCY — Go to ER immediately.","advice_ta":"அவசரநிலை — உடனடியாக மருத்துவமனைக்கு செல்லுங்கள்.","first_aid":["Call 108 NOW","Do not give food/water","Keep patient calm","Avoid bright lights","Rush to ER"],"medicines":["NO self-medication — IV antibiotics needed"],"doctor":"EMERGENCY","specialist":"Neurologist","search_terms":"emergency hospital 24 hours near me"},
    {"symptoms":"runny nose sneezing mild cough watery eyes","condition":"Common Cold","condition_ta":"சாதாரண சளி","severity":"Mild","advice":"Resolves in 7-10 days. Rest, fluids, saline spray. No antibiotics needed.","advice_ta":"7-10 நாட்களில் சரியாகும். ஓய்வு மற்றும் தண்ணீர் குடியுங்கள்.","first_aid":["Saline nasal spray","Warm fluids","Rest","Avoid cold drinks"],"medicines":["Cetirizine 10mg","Vitamin C","Saline spray","Strepsils"],"doctor":"General Physician","specialist":"ENT Specialist","search_terms":"ENT doctor clinic near me"},
    {"symptoms":"chest pain shortness breath arm sweating dizziness","condition":"Possible Cardiac Event","condition_ta":"இதய நோய்","severity":"Severe","advice":"EMERGENCY — Call 108. Chew aspirin 325mg if available.","advice_ta":"அவசரநிலை — 108 அழையுங்கள். ஆஸ்பிரின் மென்று சாப்பிடுங்கள்.","first_aid":["Call 108 immediately","Chew aspirin 325mg","Loosen clothing","Lie down","Do not eat/drink"],"medicines":["Aspirin 325mg (chew)"],"doctor":"EMERGENCY Cardiologist","specialist":"Cardiologist","search_terms":"cardiac emergency hospital near me"},
    {"symptoms":"stomach pain nausea vomiting diarrhea cramps","condition":"Gastroenteritis","condition_ta":"இரைப்பை குடலழற்சி","severity":"Mild-Moderate","advice":"ORS, bland diet, rest. See doctor if lasts more than 2 days.","advice_ta":"ORS குடியுங்கள். 2 நாட்களுக்கு மேல் இருந்தால் மருத்துவரை பாருங்கள்.","first_aid":["ORS every 15 mins","Avoid spicy/fatty food","Bland diet","Rest","Wash hands"],"medicines":["ORS (Electral)","Domperidone","Ondansetron","Probiotics"],"doctor":"General Physician","specialist":"Gastroenterologist","search_terms":"gastro doctor hospital near me"},
    {"symptoms":"high fever body ache joint pain rash dengue","condition":"Dengue Fever","condition_ta":"டெங்கு காய்ச்சல்","severity":"Moderate-Severe","advice":"Blood test immediately. Avoid aspirin. Drink coconut water. Monitor platelet count.","advice_ta":"இரத்த பரிசோதனை செய்யுங்கள். ஆஸ்பிரின் தவிருங்கள்.","first_aid":["CBC blood test","Coconut water","Stay hydrated","Monitor rashes","Rest"],"medicines":["Paracetamol ONLY","ORS","Papaya leaf extract"],"doctor":"General Physician","specialist":"Infectious Disease Specialist","search_terms":"dengue blood test hospital near me"},
    {"symptoms":"sore throat swallowing glands fever white patches","condition":"Strep Throat","condition_ta":"தொண்டை நோய்","severity":"Moderate","advice":"Doctor for throat swab. Antibiotics if bacterial.","advice_ta":"தொண்டை பரிசோதனைக்கு மருத்துவரை பாருங்கள்.","first_aid":["Salt water gargle","Warm liquids","Ice chips","Rest voice"],"medicines":["Amoxicillin (prescribed)","Paracetamol","Betadine gargle"],"doctor":"General Physician","specialist":"ENT Specialist","search_terms":"ENT specialist hospital near me"},
    {"symptoms":"fever chills sweating fatigue malaria muscle pain","condition":"Malaria (Possible)","condition_ta":"மலேரியா","severity":"Moderate-Severe","advice":"Blood smear test immediately. Requires prescription treatment.","advice_ta":"உடனடியாக இரத்த பரிசோதனை செய்யுங்கள்.","first_aid":["Blood test now","Paracetamol for fever","Fluids","Mosquito net","Full-sleeve clothing"],"medicines":["Artemisinin (prescribed only)","Paracetamol"],"doctor":"General Physician","specialist":"Infectious Disease Specialist","search_terms":"malaria test hospital near me"},
    {"symptoms":"burning urination frequent back pain cloudy urine","condition":"UTI","condition_ta":"சிறுநீர் தொற்று","severity":"Mild-Moderate","advice":"Urine culture test. Antibiotics as prescribed. Drink lots of water.","advice_ta":"சிறுநீர் பரிசோதனை செய்யுங்கள். அதிக தண்ணீர் குடியுங்கள்.","first_aid":["2-3 litres water daily","Urinate frequently","Avoid caffeine","Good hygiene","Warm compress"],"medicines":["Nitrofurantoin (prescribed)","Cranberry supplements"],"doctor":"General Physician","specialist":"Urologist","search_terms":"urologist hospital near me"},
    {"symptoms":"severe headache nausea light sound sensitivity migraine","condition":"Migraine","condition_ta":"ஒற்றைத் தலைவலி","severity":"Moderate","advice":"Dark quiet room, cold compress, water. Avoid screens.","advice_ta":"இருட்டான அமைதியான அறையில் ஓய்வெடுங்கள்.","first_aid":["Dark quiet room","Cold compress","Drink water","Avoid screens"],"medicines":["Sumatriptan (prescribed)","Ibuprofen","Domperidone for nausea"],"doctor":"General Physician","specialist":"Neurologist","search_terms":"neurologist hospital near me"},
    {"symptoms":"cough wheezing shortness chest tight asthma night","condition":"Asthma / Bronchitis","condition_ta":"ஆஸ்துமா","severity":"Moderate","advice":"Use rescue inhaler. Avoid dust/smoke. Doctor for long-term plan.","advice_ta":"ஸால்புட்டமால் ஸ்ப்ரே பயன்படுத்துங்கள்.","first_aid":["Salbutamol inhaler","Sit upright","Calm breathing","Avoid triggers"],"medicines":["Salbutamol inhaler","Budesonide (prescribed)","Montelukast"],"doctor":"General Physician","specialist":"Pulmonologist","search_terms":"pulmonologist chest doctor near me"},
    {"symptoms":"joint pain swelling morning stiffness arthritis","condition":"Arthritis","condition_ta":"மூட்டு வாதம்","severity":"Moderate","advice":"Ice packs, rest, gentle exercise. Physiotherapy helps.","advice_ta":"பனி ஒத்தடம் கொடுங்கள். ஓய்வு எடுங்கள்.","first_aid":["Ice pack 15-20 mins","Rest joint","Gentle exercises","Warm compress for stiffness"],"medicines":["Ibuprofen 400mg","Diclofenac gel","Calcium + Vit D","Glucosamine"],"doctor":"General Physician","specialist":"Rheumatologist","search_terms":"rheumatologist orthopaedic hospital near me"},
    {"symptoms":"skin rash itching hives swelling allergy","condition":"Allergic Reaction","condition_ta":"ஒவ்வாமை","severity":"Mild-Severe","advice":"Remove allergen. Antihistamine. Call 108 for breathing difficulty.","advice_ta":"ஒவ்வாமையை தவிருங்கள். ஆன்டிஹிஸ்டமின் எடுங்கள்.","first_aid":["Remove allergen","Cetirizine 10mg","Cold compress","Do NOT scratch","Call 108 if breathing issues"],"medicines":["Cetirizine 10mg","Hydrocortisone cream","Calamine lotion"],"doctor":"General Physician","specialist":"Dermatologist / Allergist","search_terms":"dermatologist allergist near me"},
    {"symptoms":"eye redness itching discharge conjunctivitis pink","condition":"Conjunctivitis","condition_ta":"கண் சிவப்பு","severity":"Mild","advice":"Avoid touching eyes, separate towels, see doctor for drops.","advice_ta":"கண்களை தொடாதீர்கள். தனி துண்டு பயன்படுத்துங்கள்.","first_aid":["Wash eyes with water","Warm compress","No contact lenses","Separate towels"],"medicines":["Moxifloxacin drops (prescribed)","Lubricating drops","Artificial tears"],"doctor":"General Physician","specialist":"Ophthalmologist","search_terms":"eye doctor ophthalmologist near me"},
]

# ── Chatbot ───────────────────────────────────────────────────
CHATBOT_KB = {
    "fever":"Fever >37.5°C: rest, fluids, paracetamol. See doctor if >103°F, lasts 3+ days, or has stiff neck/rash.",
    "காய்ச்சல்":"காய்ச்சல் >37.5°C: ஓய்வு, தண்ணீர், பாராசிட்டமால். 103°F மேலே அல்லது கழுத்து விறைப்பு இருந்தால் மருத்துவரை பாருங்கள்.",
    "paracetamol":"Paracetamol (Dolo 650): Adult 500-1000mg every 6-8 hrs. Max 4g/day. No alcohol.",
    "headache":"Mild headache: water, rest, paracetamol. Sudden severe + stiff neck = emergency (108).",
    "cold":"Common cold: viral, no antibiotics. Rest, saline spray, cetirizine. 7-10 days.",
    "சளி":"சாதாரண சளி: ஆன்டிபயாடிக் தேவையில்லை. ஓய்வு, நாசி ஸ்ப்ரே.",
    "bmi":"BMI = weight(kg) / height(m)². Normal: 18.5-24.9. Use our BMI Calculator tab for detailed analysis!",
    "weight":"Use the BMI Calculator tab to check your ideal weight and health score!",
    "emergency":"🚨 India Emergency Numbers: Ambulance: 108 | Police: 100 | Fire: 101 | Health Helpline: 1800-180-1104",
    "108":"🚨 Call 108 for free ambulance service available 24/7 across India.",
    "doctor":"See a doctor: fever >103°F, symptoms >7 days, breathing difficulty, chest pain, severe headache.",
    "dengue":"Dengue: high fever, body ache, eye pain. CBC blood test immediately. Avoid aspirin.",
    "டெங்கு":"டெங்கு: அதிக காய்ச்சல், உடல் வலி. இரத்த பரிசோதனை செய்யுங்கள். ஆஸ்பிரின் தவிருங்கள்.",
    "diabetes":"Diabetes: monitor blood sugar, balanced diet, exercise, medication. Low sugar signs: shakiness, sweating = eat sugar.",
    "first aid":"Cuts: clean+pressure+bandage. Burns: cool 10min water. Choking: Heimlich. Unconscious: check breathing+call 108.",
    "stomach":"Stomach pain+vomiting: ORS, bland diet. Severe lower right pain = appendicitis emergency (108).",
    "வயிற்று":"வயிற்று வலி + வாந்தி: ORS குடியுங்கள். வலது கீழ் வயிற்றில் கடுமையான வலி = அவசரநிலை.",
    "report":"Use the 📄 Health Report tab to generate and download your PDF health report!",
    "pdf":"Click the 📄 Health Report tab then Download PDF to get your personalized health report!",
}

def chat_reply(message):
    ml = message.lower()
    for k, v in CHATBOT_KB.items():
        if k.lower() in ml or k in message:
            return v
    translated = translate_tamil(message)
    vec = model.encode(translated).tolist()
    hits = endee.search(vec, limit=1)["results"]
    if hits and hits[0]["score"] > 0.3:
        p = hits[0]["payload"]
        s = round(hits[0]["score"] * 100, 1)
        is_ta = any(ord(c) > 2944 for c in message)
        if is_ta:
            return (f"நீங்கள் விவரிப்பது **{p.get('condition_ta', p['condition'])}** போல் தெரிகிறது (~{s}% பொருத்தம்).\n\n"
                    f"**ஆலோசனை:** {p.get('advice_ta', p['advice'])}\n\n**மருத்துவர்:** {p['doctor']}\n\n⚠️ இது நோய் கண்டறிதல் அல்ல.")
        return (f"This sounds like **{p['condition']}** (~{s}% match).\n\n"
                f"**Advice:** {p['advice']}\n\n**See:** {p['doctor']}\n\n⚠️ Not a diagnosis — consult a real doctor.")
    return "I'm not sure. Describe symptoms clearly (e.g. 'fever and cough') or ask about a condition.\n\nதமிழிலும் கேட்கலாம் — உதாரணம்: 'காய்ச்சல் மற்றும் இருமல்'\n\nFor emergencies call **108**."

# ── Setup DB ──────────────────────────────────────────────────
def setup_db():
    print("Embedding medical knowledge base into EndeeVectorDB...")
    endee.insert([{"id": i+1, "vector": model.encode(d["symptoms"]).tolist(), "payload": d} for i, d in enumerate(MEDICAL_DATA)])

# ── PDF Report Generator ──────────────────────────────────────
def generate_pdf_report(patient, symptoms, conditions, bmi_data=None):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                             topMargin=15*mm, bottomMargin=15*mm,
                             leftMargin=20*mm, rightMargin=20*mm)
    styles = getSampleStyleSheet()
    W = A4[0] - 40*mm

    # Custom styles
    title_style  = ParagraphStyle("title",  fontSize=22, textColor=colors.HexColor("#4361ee"), alignment=TA_CENTER, fontName="Helvetica-Bold", spaceAfter=4)
    sub_style    = ParagraphStyle("sub",    fontSize=10, textColor=colors.grey, alignment=TA_CENTER, spaceAfter=10)
    h1_style     = ParagraphStyle("h1",     fontSize=13, textColor=colors.HexColor("#4361ee"), fontName="Helvetica-Bold", spaceBefore=12, spaceAfter=6)
    h2_style     = ParagraphStyle("h2",     fontSize=11, textColor=colors.HexColor("#1a1a2e"), fontName="Helvetica-Bold", spaceBefore=8, spaceAfter=4)
    body_style   = ParagraphStyle("body",   fontSize=9,  textColor=colors.HexColor("#374151"), leading=14, spaceAfter=3)
    small_style  = ParagraphStyle("small",  fontSize=8,  textColor=colors.grey, spaceAfter=2)
    warn_style   = ParagraphStyle("warn",   fontSize=9,  textColor=colors.HexColor("#92400e"), leading=13)
    sev_severe   = ParagraphStyle("severe", fontSize=9,  textColor=colors.HexColor("#b91c1c"), fontName="Helvetica-Bold")
    sev_moderate = ParagraphStyle("mod",    fontSize=9,  textColor=colors.HexColor("#92400e"), fontName="Helvetica-Bold")
    sev_mild     = ParagraphStyle("mild",   fontSize=9,  textColor=colors.HexColor("#166534"), fontName="Helvetica-Bold")

    story = []

    # ── Header ──────────────────────────────────────
    story.append(Paragraph("🏥 MediCheck AI", title_style))
    story.append(Paragraph("AI-Powered Health Report", sub_style))
    story.append(HRFlowable(width=W, thickness=2, color=colors.HexColor("#4361ee")))
    story.append(Spacer(1, 8))

    # ── Patient Info Table ───────────────────────────
    story.append(Paragraph("Patient Information", h1_style))
    now = datetime.datetime.now().strftime("%d %b %Y, %I:%M %p")
    pat_data = [
        ["Name", patient.get("name") or "Anonymous",  "Date", now],
        ["Age",  str(patient.get("age") or "—"),       "Language", patient.get("lang", "English").upper()],
    ]
    pat_table = Table(pat_data, colWidths=[30*mm, 65*mm, 25*mm, 50*mm])
    pat_table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#eff6ff")),
        ("BACKGROUND", (2,0), (2,-1), colors.HexColor("#eff6ff")),
        ("FONTNAME",   (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTNAME",   (2,0), (2,-1), "Helvetica-Bold"),
        ("FONTSIZE",   (0,0), (-1,-1), 9),
        ("GRID",       (0,0), (-1,-1), 0.5, colors.HexColor("#d1d5db")),
        ("ROWBACKGROUNDS", (0,0), (-1,-1), [colors.white, colors.HexColor("#f9fafb")]),
        ("PADDING",    (0,0), (-1,-1), 6),
    ]))
    story.append(pat_table)
    story.append(Spacer(1, 6))

    # ── Symptoms ─────────────────────────────────────
    story.append(Paragraph("Reported Symptoms", h1_style))
    story.append(Paragraph(symptoms, body_style))
    story.append(Spacer(1, 6))

    # ── Conditions ───────────────────────────────────
    story.append(Paragraph("AI Analysis Results", h1_style))
    story.append(Paragraph("The following conditions were identified using Endee Vector DB semantic similarity search:", small_style))
    story.append(Spacer(1, 4))

    for idx, c in enumerate(conditions):
        rank = ["1st", "2nd", "3rd"][idx] if idx < 3 else f"{idx+1}th"
        sev  = c.get("severity", "")
        sev_st = sev_severe if "severe" in sev.lower() and "moderate" not in sev.lower() else (sev_moderate if "moderate" in sev.lower() else sev_mild)

        # Condition header row
        cond_header = Table([[
            Paragraph(f"{rank} Match: {c['condition']}", h2_style),
            Paragraph(f"Match: {c['match']}%  |  Severity: {sev}", sev_st)
        ]], colWidths=[100*mm, 70*mm])
        cond_header.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,-1), colors.HexColor("#f0f4ff")),
            ("GRID",       (0,0), (-1,-1), 0.5, colors.HexColor("#c7d2fe")),
            ("PADDING",    (0,0), (-1,-1), 6),
            ("VALIGN",     (0,0), (-1,-1), "MIDDLE"),
        ]))
        story.append(cond_header)

        # Details table
        fa_str  = "\n".join(f"• {f}" for f in c.get("first_aid", []))
        med_str = "\n".join(f"• {m}" for m in c.get("medicines", []))
        det_data = [
            ["Advice",     Paragraph(c.get("advice", ""), body_style)],
            ["First Aid",  Paragraph(fa_str,  body_style)],
            ["Medicines",  Paragraph(med_str, body_style)],
            ["Doctor",     Paragraph(f"{c.get('doctor','')}\nSpecialist: {c.get('specialist','')}", body_style)],
        ]
        det_table = Table(det_data, colWidths=[28*mm, 142*mm])
        det_table.setStyle(TableStyle([
            ("FONTNAME",   (0,0), (0,-1), "Helvetica-Bold"),
            ("FONTSIZE",   (0,0), (-1,-1), 9),
            ("GRID",       (0,0), (-1,-1), 0.3, colors.HexColor("#e5e7eb")),
            ("ROWBACKGROUNDS", (0,0), (-1,-1), [colors.white, colors.HexColor("#f9fafb")]),
            ("PADDING",    (0,0), (-1,-1), 5),
            ("VALIGN",     (0,0), (-1,-1), "TOP"),
            ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#f0f4ff")),
        ]))
        story.append(det_table)
        story.append(Spacer(1, 8))

    # ── BMI section (if provided) ─────────────────────
    if bmi_data:
        story.append(HRFlowable(width=W, thickness=1, color=colors.HexColor("#d1d5db")))
        story.append(Paragraph("BMI & Health Assessment", h1_style))
        bmi_rows = [
            ["Height",        f"{bmi_data.get('height')} cm",
             "Weight",        f"{bmi_data.get('weight')} kg"],
            ["BMI",           f"{bmi_data.get('bmi')}",
             "Category",      bmi_data.get('category','—')],
            ["Ideal Weight",  f"{bmi_data.get('ideal_min')}-{bmi_data.get('ideal_max')} kg",
             "Health Score",  f"{bmi_data.get('health_score')}/100"],
            ["Daily Calories",f"{bmi_data.get('calories')} kcal",
             "Risk Level",    bmi_data.get('risk','—')],
        ]
        bmi_table = Table(bmi_rows, colWidths=[35*mm, 55*mm, 35*mm, 45*mm])
        bmi_table.setStyle(TableStyle([
            ("BACKGROUND",    (0,0), (0,-1), colors.HexColor("#e0f7fa")),
            ("BACKGROUND",    (2,0), (2,-1), colors.HexColor("#e0f7fa")),
            ("FONTNAME",      (0,0), (0,-1), "Helvetica-Bold"),
            ("FONTNAME",      (2,0), (2,-1), "Helvetica-Bold"),
            ("FONTSIZE",      (0,0), (-1,-1), 9),
            ("GRID",          (0,0), (-1,-1), 0.5, colors.HexColor("#a7f3d0")),
            ("ROWBACKGROUNDS",(0,0), (-1,-1), [colors.white, colors.HexColor("#f0fdf4")]),
            ("PADDING",       (0,0), (-1,-1), 6),
        ]))
        story.append(bmi_table)
        story.append(Spacer(1, 8))

        # ── Vector DB: BMI-linked health risk conditions ──────────
        risk_conds = bmi_data.get("risk_conditions", [])
        if risk_conds:
            story.append(Paragraph(
                "Vector DB Risk Analysis — Conditions Associated with Your BMI Profile",
                ParagraphStyle("vdbH", fontSize=11, textColor=colors.HexColor("#7b2d8b"),
                               fontName="Helvetica-Bold", spaceBefore=8, spaceAfter=4)))
            story.append(Paragraph(
                f"Query used: \"{bmi_data.get('vector_query','')}\"  |  Source: {bmi_data.get('db_source','Endee Vector DB')}",
                ParagraphStyle("vdbSub", fontSize=8, textColor=colors.HexColor("#6b21a8"), spaceAfter=6, fontName="Helvetica-Oblique")))

            vdb_rows = [["Condition", "Semantic Match %", "Severity", "Preventive Advice"]]
            for rc in risk_conds:
                vdb_rows.append([
                    rc.get("condition",""),
                    f"{rc.get('match',0)}%",
                    rc.get("severity",""),
                    rc.get("advice","")[:80] + ("…" if len(rc.get("advice","")) > 80 else ""),
                ])
            vdb_table = Table(vdb_rows, colWidths=[38*mm, 22*mm, 28*mm, 82*mm])
            vdb_table.setStyle(TableStyle([
                ("BACKGROUND",    (0,0), (-1,0),  colors.HexColor("#f5f3ff")),
                ("FONTNAME",      (0,0), (-1,0),  "Helvetica-Bold"),
                ("FONTSIZE",      (0,0), (-1,-1), 8),
                ("GRID",          (0,0), (-1,-1), 0.4, colors.HexColor("#c4b5fd")),
                ("ROWBACKGROUNDS",(0,1), (-1,-1), [colors.white, colors.HexColor("#faf5ff")]),
                ("PADDING",       (0,0), (-1,-1), 5),
                ("VALIGN",        (0,0), (-1,-1), "TOP"),
            ]))
            story.append(vdb_table)
        story.append(Spacer(1, 6))

    # ── Disclaimer ────────────────────────────────────
    story.append(HRFlowable(width=W, thickness=1, color=colors.HexColor("#fbbf24")))
    story.append(Spacer(1, 4))
    story.append(Paragraph("⚠️ Medical Disclaimer", ParagraphStyle("warnH", fontSize=10, fontName="Helvetica-Bold", textColor=colors.HexColor("#92400e"), spaceAfter=3)))
    story.append(Paragraph(
        "This report is generated by MediCheck AI for educational and informational purposes only. "
        "It is NOT a medical diagnosis and should NOT replace professional medical advice. "
        "Always consult a qualified healthcare professional for any health concerns. "
        "For emergencies, call 108 immediately.",
        warn_style))
    story.append(Spacer(1, 6))
    story.append(Paragraph(f"Generated by MediCheck AI v4 · {now} · Powered by Endee Vector DB",
        ParagraphStyle("footer", fontSize=7, textColor=colors.grey, alignment=TA_CENTER)))

    doc.build(story)
    buf.seek(0)
    return buf

# ── BMI Calculator ────────────────────────────────────────────
def calc_bmi(height_cm, weight_kg, age, gender):
    h = height_cm / 100
    bmi = round(weight_kg / (h * h), 1)

    if bmi < 18.5:   cat, risk = "Underweight", "Moderate"
    elif bmi < 25.0: cat, risk = "Normal Weight", "Low"
    elif bmi < 30.0: cat, risk = "Overweight", "Moderate"
    else:            cat, risk = "Obese", "High"

    ideal_min = round(18.5 * h * h, 1)
    ideal_max = round(24.9 * h * h, 1)

    # Harris-Benedict BMR → TDEE (moderate activity)
    if gender == "male":
        bmr = 88.362 + 13.397 * weight_kg + 4.799 * height_cm - 5.677 * age
    else:
        bmr = 447.593 + 9.247 * weight_kg + 3.098 * height_cm - 4.330 * age
    calories = round(bmr * 1.55)

    # Health score
    if   bmi < 15:   score = 20
    elif bmi < 18.5: score = 50
    elif bmi < 25:   score = 95
    elif bmi < 27:   score = 80
    elif bmi < 30:   score = 60
    elif bmi < 35:   score = 40
    else:            score = 25

    # Age adjustment
    if   age < 18:  score = min(100, score + 5)
    elif age > 60:  score = max(10,  score - 10)

    return {"bmi": bmi, "category": cat, "risk": risk, "ideal_min": ideal_min,
            "ideal_max": ideal_max, "calories": calories, "health_score": score,
            "height": height_cm, "weight": weight_kg, "age": age, "gender": gender}

# ── Routes ─────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    d        = request.json
    symptoms = d.get('symptoms', '').strip()
    if not symptoms:
        return jsonify({"error": "No symptoms provided"}), 400

    translated = translate_tamil(symptoms)
    vec  = model.encode(translated).tolist()
    hits = endee.search(vec, limit=3)["results"]
    lang = d.get('lang', 'en')

    conditions = []
    for h in hits:
        p = h["payload"]
        s = round(h["score"] * 100, 1)
        conditions.append({
            "condition":    p.get("condition_ta" if lang=="ta" else "condition", p["condition"]),
            "condition_en": p["condition"],
            "match":        s,
            "advice":       p.get("advice_ta" if lang=="ta" else "advice", p["advice"]),
            "severity":     p["severity"],
            "first_aid":    p.get("first_aid", []),
            "medicines":    p.get("medicines", []),
            "doctor":       p["doctor"],
            "specialist":   p["specialist"],
            "search_terms": p["search_terms"],
        })

    entry = {
        "date":       datetime.datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "name":       d.get("name") or "Anonymous",
        "age":        d.get("age") or "",
        "symptoms":   symptoms,
        "top_result": conditions[0]["condition_en"] if conditions else "Unknown",
        "severity":   conditions[0]["severity"] if conditions else "Unknown",
        "lang":       lang,
        "conditions": conditions,
    }
    history = _read(HISTORY_FILE)
    history.insert(0, entry)
    _write(HISTORY_FILE, history[:100])

    return jsonify({"symptoms": symptoms, "conditions": conditions, "lang": lang})

@app.route('/chat', methods=['POST'])
def chat():
    msg = request.json.get('message', '').strip()
    return jsonify({"response": chat_reply(msg) if msg else "Please type a message!"})

@app.route('/history',     methods=['GET'])
def get_history():   return jsonify(_read(HISTORY_FILE))

@app.route('/history',     methods=['DELETE'])
def del_history():
    if os.path.exists(HISTORY_FILE): os.remove(HISTORY_FILE)
    return jsonify({"status": "cleared"})

@app.route('/stats',       methods=['GET'])
def stats():
    history = _read(HISTORY_FILE)
    ccount, scount, weekly = {}, {"Mild":0,"Moderate":0,"Severe":0}, {}
    for h in history:
        c = h.get("top_result","?"); ccount[c] = ccount.get(c,0)+1
        s = h.get("severity","")
        if "severe" in s.lower() and "moderate" not in s.lower(): scount["Severe"]+=1
        elif "moderate" in s.lower(): scount["Moderate"]+=1
        else: scount["Mild"]+=1
        try:
            dt = datetime.datetime.strptime(h["date"],"%d %b %Y, %I:%M %p")
            wk = dt.strftime("%d %b"); weekly[wk] = weekly.get(wk,0)+1
        except: pass
    return jsonify({"total":len(history),"condition_count":ccount,"severity_count":scount,"weekly":weekly})

# ── BMI ───────────────────────────────────────────────────────
@app.route('/bmi', methods=['POST'])
def bmi_route():
    d = request.json
    try:
        result = calc_bmi(float(d["height"]), float(d["weight"]), int(d["age"]), d.get("gender","male"))

        # ── Vector DB: search for health risks linked to this BMI category ──
        bmi_val = result["bmi"]
        cat     = result["category"]

        # Build a natural language query from BMI profile
        if bmi_val < 18.5:
            query = "fatigue weakness poor nutrition underweight low immunity"
        elif bmi_val < 25:
            query = "normal healthy active fit good energy"
        elif bmi_val < 30:
            query = "joint pain fatigue breathlessness overweight obesity"
        elif bmi_val < 35:
            query = "chest pain shortness breath joint pain high blood pressure obesity"
        else:
            query = "chest pain breathing difficulty joint pain severe obesity heart risk"

        vec  = model.encode(query).tolist()
        hits = endee.search(vec, limit=3)["results"]

        risk_conditions = []
        for h in hits:
            p = h["payload"]
            s = round(h["score"] * 100, 1)
            risk_conditions.append({
                "condition": p["condition"],
                "match":     s,
                "advice":    p["advice"],
                "severity":  p["severity"],
                "doctor":    p["doctor"],
            })

        result["vector_query"]     = query
        result["risk_conditions"]  = risk_conditions
        result["db_source"]        = "Endee Vector DB — cosine similarity on BMI health profile"
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# ── Diary ─────────────────────────────────────────────────────
@app.route('/diary', methods=['GET'])
def get_diary():   return jsonify(_read(DIARY_FILE))

@app.route('/diary', methods=['POST'])
def add_diary():
    d = request.json
    diary = _read(DIARY_FILE)
    today = datetime.date.today().strftime("%Y-%m-%d")
    diary = [x for x in diary if x.get("date") != today]

    # ── Vector DB: auto-search symptoms entered in diary ──────
    sym_text = d.get("symptoms", "").strip()
    vector_match = None
    if sym_text:
        translated = translate_tamil(sym_text)
        vec  = model.encode(translated).tolist()
        hits = endee.search(vec, limit=1)["results"]
        if hits and hits[0]["score"] > 0.25:
            p = hits[0]["payload"]
            vector_match = {
                "condition": p["condition"],
                "severity":  p["severity"],
                "advice":    p["advice"],
                "match":     round(hits[0]["score"] * 100, 1),
                "db_source": "Endee Vector DB — cosine similarity"
            }

    diary.insert(0, {
        "date":         today,
        "display":      datetime.date.today().strftime("%d %b %Y"),
        "mood":         d.get("mood", "😐"),
        "mood_label":   d.get("mood_label", "Neutral"),
        "energy":       d.get("energy", 5),
        "symptoms":     sym_text,
        "notes":        d.get("notes", ""),
        "vector_match": vector_match,   # ← Vector DB result stored in diary entry
    })
    _write(DIARY_FILE, diary[:90])
    return jsonify({"status": "saved", "vector_match": vector_match})

@app.route('/diary', methods=['DELETE'])
def del_diary():
    if os.path.exists(DIARY_FILE): os.remove(DIARY_FILE)
    return jsonify({"status": "cleared"})

# ── PDF Report ────────────────────────────────────────────────
@app.route('/report/pdf', methods=['POST'])
def report_pdf():
    d          = request.json
    patient    = {"name": d.get("name"), "age": d.get("age"), "lang": d.get("lang","en")}
    symptoms   = d.get("symptoms", "")
    conditions = d.get("conditions", [])
    bmi_data   = d.get("bmi_data")   # optional

    buf  = generate_pdf_report(patient, symptoms, conditions, bmi_data)
    name = f"MediCheck_Report_{datetime.date.today()}.pdf"
    return send_file(buf, mimetype="application/pdf",
                     as_attachment=True, download_name=name)

if __name__ == '__main__':
    setup_db()
    print("\n🚀 MediCheck AI v4 running at http://localhost:5000\n")
    app.run(debug=False, port=5000)
