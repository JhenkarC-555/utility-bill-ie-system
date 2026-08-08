import re
import spacy
import dateparser
import pandas as pd
import networkx as nx

# Load spaCy model
nlp = spacy.load("en_core_web_sm")

def process_bill_text(raw_text: str):
    doc = nlp(raw_text)

    # 1. POS Tagging
    pos_data = [(t.text, t.pos_, t.dep_, t.head.text) for t in doc if not t.is_space]
    df_pos = pd.DataFrame(pos_data, columns=["Token", "POS", "Dependency", "Head"])

    # 2. Named Entity Recognition (NER)
    entities = [{"Entity": ent.text.strip(), "Label": ent.label_} 
                for ent in doc.ents if ent.label_ in ("ORG", "MONEY", "DATE", "PERSON")]
    
    # Custom Regex for Account Numbers / Invoices
    acc_matches = re.findall(r'(?:Account|Acc|Invoice)[\s:#]*([A-Z0-9\-]{6,18})', raw_text, re.IGNORECASE)
    for acc in acc_matches:
        entities.append({"Entity": acc, "Label": "ACCOUNT_NO"})
    
    df_entities = pd.DataFrame(entities).drop_duplicates().reset_index(drop=True) if entities else pd.DataFrame(columns=["Entity", "Label"])

    # 3. Relation Extraction
    orgs = [e["Entity"] for e in entities if e["Label"] == "ORG"]
    amounts = [e["Entity"] for e in entities if e["Label"] == "MONEY"]
    dates = [e["Entity"] for e in entities if e["Label"] == "DATE"]
    accs = [e["Entity"] for e in entities if e["Label"] == "ACCOUNT_NO"]
    
    relations = []
    if orgs and accs:
        relations.append({"Subject": orgs[0], "Relation": "ISSUED_TO/ACC", "Object": accs[0]})
    if orgs and amounts:
        relations.append({"Subject": orgs[0], "Relation": "BILLED_AMOUNT", "Object": amounts[0]})
    if amounts and dates:
        relations.append({"Subject": amounts[0], "Relation": "DUE_BY", "Object": dates[0]})
    
    df_relations = pd.DataFrame(relations) if relations else pd.DataFrame(columns=["Subject", "Relation", "Object"])

    # 4. Entity-Relation Knowledge Graph (G_rel)
    G_rel = nx.DiGraph()
    for _, row in df_relations.iterrows():
        G_rel.add_edge(row["Subject"], row["Object"], label=row["Relation"])

    # 5. Event Extraction & ISO Date Normalization
    patterns = [
        ("Meter Reading", r'(?:reading\s*date|read)[\s:]*([A-Za-z0-9,\s\/]+)'),
        ("Bill Generated", r'(?:bill\s*date|statement\s*date|invoice\s*date)[\s:]*([A-Za-z0-9,\s\/]+)'),
        ("Payment Due", r'(?:due\s*date|pay\s*by)[\s:]*([A-Za-z0-9,\s\/]+)')
    ]
    events = []
    for name, pat in patterns:
        m = re.search(pat, raw_text, re.IGNORECASE)
        if m:
            raw_dt = m.group(1).split('\n')[0].strip()
            parsed = dateparser.parse(raw_dt)
            if parsed:
                events.append({"Event": name, "Raw": raw_dt, "ISO_Date": parsed.strftime("%Y-%m-%d")})
    
    df_events = pd.DataFrame(events).sort_values("ISO_Date").reset_index(drop=True) if events else pd.DataFrame(columns=["Event", "Raw", "ISO_Date"])

    # 6. Temporal Graph Construction (G_temp)
    G_temp = nx.DiGraph()
    prev = None
    for idx, row in df_events.iterrows():
        node = f"{row['Event']}\n({row['ISO_Date']})"
        G_temp.add_node(node)
        if prev:
            G_temp.add_edge(prev, node, label="BEFORE")
        prev = node

    return df_pos, df_entities, df_relations, df_events, G_rel, G_temp