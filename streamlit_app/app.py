"""Glaucoma-v3 explainability viewer: Grad-CAM and LIME for the best model of each unseen hospital.
Run:  streamlit run app.py"""
import json, os
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "data", "xai.json")))
IMG = lambda *p: os.path.join(HERE, "images", *p)
MAROON, NAVY = "#B8114F", "#3B4C8C"
DS = {"ACRIMA": "ACRIMA", "DRISHTI": "DRISHTI-GS", "LAG": "LAG"}
TRAIN_ON = {"ACRIMA": "DRISHTI-GS + LAG", "DRISHTI": "ACRIMA + LAG", "LAG": "ACRIMA + DRISHTI-GS"}
NAMES = {"custom_cnn": "Custom CNN", "deit_small": "DeiT-S", "swin_tiny": "Swin-T"}
KIND = {"TP": "Glaucoma caught (TP)", "TN": "Healthy cleared (TN)", "FP": "False alarm (FP)", "FN": "Glaucoma missed (FN)"}

st.set_page_config(page_title="Glaucoma – Grad-CAM & LIME", page_icon="👁️", layout="wide")
st.markdown(f"""<style>
h1, h2, h3 {{ color: {MAROON}; font-family: Georgia, serif; }}
div[data-testid="stMetricValue"] {{ color: {NAVY}; }}
</style>""", unsafe_allow_html=True)

st.sidebar.title("Explainability")
d = st.sidebar.radio("Unseen hospital", list(DS), format_func=lambda k: f"{DS[k]} – {NAMES[R['best'][k]['model']]}")
kinds = st.sidebar.multiselect("Cases to show", list(KIND), default=list(KIND), format_func=KIND.get)
st.sidebar.markdown("---")
st.sidebar.markdown("**Grad-CAM** – red = parts of the photo the decision depends on most.")
st.sidebar.markdown("**LIME** – the photo is cut into small patches. "
                    "<span style='color:#C0392B'><b>Red</b></span> patches push the model towards *glaucoma*, "
                    "<span style='color:#2E5AAC'><b>blue</b></span> patches push it towards *normal*.", unsafe_allow_html=True)

b = R["best"][d]; g = R["gradcam"][d]; l = R["lime"].get(d)
st.title("Where does the model look? — Grad-CAM & LIME")
st.markdown(f"**{NAMES[b['model']]}** &nbsp;·&nbsp; trained on {TRAIN_ON[d]} &nbsp;·&nbsp; tested on **{DS[d]}** (never seen) "
            f"&nbsp;·&nbsp; test AUC {b['auc']:.3f}")
c = st.columns(3)
c[0].metric("Grad-CAM heat on optic disc", f"{100 * g['disc_share']:.0f}%")
c[1].metric("LIME 'glaucoma' weight on optic disc", f"{100 * l['disc_share']:.0f}%" if l else "–")
c[2].metric("Grad-CAM faithful?", "Yes" if g["drop_heat"] > g["drop_random"] else "No",
            help="Hiding the hottest Grad-CAM pixels should lower the model's confidence more than hiding random pixels.")

def show(col, path, cap):
    try:
        col.image(path, caption=cap, width="stretch")          # new Streamlit
    except Exception:
        col.image(path, caption=cap, use_container_width=True)  # older Streamlit


ex = [e for e in R["examples"][d] if e["kind"] in kinds]
if not ex:
    st.info("Pick at least one case type in the sidebar.")
for kind in [k for k in KIND if k in kinds]:
    items = [e for e in ex if e["kind"] == kind]
    if not items:
        continue
    st.subheader(KIND[kind])
    for e in items:
        cols = st.columns([1, 1, 1, 0.9])
        show(cols[0], IMG("xai", e["file"] + "_photo.png"), "Photo")
        show(cols[1], IMG("xai", e["file"] + "_cam.png"), "Grad-CAM")
        lf = IMG("lime", e["file"] + "_lime.png")
        if os.path.exists(lf):
            show(cols[2], lf, "LIME")
        else:
            cols[2].caption("LIME not available")
        if "p" in e:
            cols[3].markdown(f"P(glaucoma) = **{e['p']:.2f}**")
        if "lime_disc_share" in e:
            cols[3].markdown(f"LIME 'glaucoma' weight on disc: **{100 * e['lime_disc_share']:.0f}%**")

with st.expander("How to read these maps"):
    st.write("Both methods try to show which parts of the photo drove the model's answer. Grad-CAM uses the model's "
             "internal gradients; LIME hides patches of the photo many times and watches how the answer changes. "
             "When both point at the optic disc (the bright circle in the centre), the model is probably looking where "
             "an eye doctor would. When they disagree or point elsewhere, the explanation should not be trusted on its own.")
