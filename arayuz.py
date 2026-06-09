import os
# .pkl dosyaları bu script ile aynı klasörde olmalı
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

import streamlit as st
import joblib
import pandas as pd
import numpy as np

# --- 1. SAYFA KONFİGÜRASYONU ---
st.set_page_config(
    page_title="HepatoVision AI | Karaciğer Analizi",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. SESSION STATE ---
if "aktif_sayfa" not in st.session_state:
    st.session_state.aktif_sayfa = "Analiz Paneli"
if "hasta_gecmisi" not in st.session_state:
    st.session_state.hasta_gecmisi = []

# --- 3. CSS ---
st.markdown("""
    <style>
    .stApp { background-color: #f4f7f9; }
    [data-testid="stSidebar"] { background-color: #0B2259; }

    /* Ana sayfa butonu (Geniş analiz başlatma butonu vb.) */
    .stButton>button {
        background: linear-gradient(135deg, #0B2259 0%, #800000 100%);
        color: white; border: none; padding: 15px 30px;
        border-radius: 12px; font-weight: bold; font-size: 20px;
        transition: all 0.3s ease; box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        width: 100%;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(0,0,0,0.3); color: #ffdae0;
    }

    /* Sidebar menü butonları (Pasif durumdakiler) */
    [data-testid="stSidebar"] .stButton>button {
        background: transparent !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        font-size: 15px !important;
        font-weight: 400 !important;
        padding: 10px 15px !important; /* Aktif HTML div'i ile aynı iç boşluk */
        width: 100% !important;
        
        /* İçeriği tamamen sola yaslamak ve dikeyde ortalamak için */
        display: flex !important;
        justify-content: flex-start !important;
        align-items: center !important;
        box-shadow: none !important;
    }

    /* Streamlit butonunun içindeki alt kapsayıcıyı (wrapper) sola yasla */
    [data-testid="stSidebar"] .stButton>button > div {
        display: flex !important;
        justify-content: flex-start !important;
        align-items: center !important;
        width: 100% !important;
    }

    /* Buton metninin kendi hizalamasını ve dış boşluklarını sıfırla */
    [data-testid="stSidebar"] .stButton>button div p {
        margin: 0 !important;
        padding: 0 !important;
        text-align: left !important;
    }

    [data-testid="stSidebar"] .stButton>button:hover {
        background: rgba(255,255,255,0.1) !important;
        transform: none !important;
        box-shadow: none !important;
        color: white !important;
    }

    h1 { color: #0B2259; font-family: 'Helvetica Neue', sans-serif; font-weight: 800; }
    .section-head {
        color: #800000; font-weight: bold;
        border-left: 5px solid #0B2259;
        padding-left: 10px; margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# --- 4. MODEL YÜKLEME ---
@st.cache_resource
def load_assets():
    try:
        m = joblib.load(os.path.join(BASE_DIR, "karaciger_modeli.pkl"))
        s = joblib.load(os.path.join(BASE_DIR, "standart_olcekleyici.pkl"))
        med = joblib.load(os.path.join(BASE_DIR, "medyan_degerler.pkl"))
        return m, s, med
    except Exception as e:
        st.error(f"Model yüklenemedi: {e}")
        st.info(f"Aranan klasör: {BASE_DIR}")
        return None, None, None

model, scaler, medyanlar = load_assets()

# --- 5. SIDEBAR ---
with st.sidebar:
    col_logo, col_title = st.columns([1, 2.5])
    with col_logo:
        st.markdown(
            """
            <div style='text-align:center; padding-top:6px;'>
                <img src='https://img.icons8.com/color/96/liver.png' width='50'>
            </div>
            """, 
            unsafe_allow_html=True
        )
    with col_title:
        st.markdown("""
            <div style='padding-top:8px'>
                <span style='color:white; font-size:17px; font-weight:700;'>HepatoVision AI</span><br>
                <span style='color:#a0aec0; font-size:11px;'>Fırat Üniversitesi<br>Yazılım Mühendisliği</span>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#1e3a6e; margin: 18px 0 10px 0'>", unsafe_allow_html=True)
    st.markdown("<p style='color:#8892a4; font-size:11px; letter-spacing:2px; margin-bottom:10px;'>MENÜ</p>", unsafe_allow_html=True)

    menu_items = [
        ("🔵", "Analiz Paneli"),
        ("🟣", "Hasta Geçmişi"),
        ("🟢", "Referans Değerler"),
        ("🟠", "Raporlar"),
    ]

    for icon, label in menu_items:
        aktif = st.session_state.aktif_sayfa == label
        badge = f" <span style='background:#ff4b4b; padding:1px 6px; border-radius:10px; font-size:10px; margin-left:auto;'>{len(st.session_state.hasta_gecmisi)}</span>" if label == "Hasta Geçmişi" and len(st.session_state.hasta_gecmisi) > 0 else ""

        if aktif:
            st.markdown(f"""
                <div style='
                    background: linear-gradient(135deg, #0B2259 0%, #800000 100%);
                    border-radius: 8px;
                    padding: 10px 15px;
                    margin-bottom: 5px;
                    color: white;
                    font-size: 15px;
                    font-weight: 700;
                    display: flex;
                    align-items: center;
                '>
                    <span style='width: 25px; display: inline-block;'>{icon}</span>
                    <span style='margin-left: 10px; flex-grow: 1; display: flex; align-items: center; justify-content: space-between;'>
                        {label}{badge}
                    </span>
                </div>
            """, unsafe_allow_html=True)
        else:
            # st.button içinde markdown ikonunu ve metni düzgün ayırmak için bir sütun yapısı gibi davranmasını sağladık
            button_text = f"{icon}    {label}" # Normal boşluk karakterleri kullanıldı
            if st.button(button_text, key=f"btn_{label}", use_container_width=True):
                st.session_state.aktif_sayfa = label
                st.rerun()

    st.markdown("<hr style='border-color:#1e3a6e; margin: 14px 0'>", unsafe_allow_html=True)

    # Ayarlar Butonu Hizalaması
    if st.session_state.aktif_sayfa == "Ayarlar":
        st.markdown(f"""
            <div style='
                background: linear-gradient(135deg, #0B2259 0%, #800000 100%);
                border-radius: 8px;
                padding: 10px 15px;
                color: white;
                font-size: 15px;
                font-weight: 700;
                display: flex;
                align-items: center;
            '>
                <span style='width: 25px; display: inline-block;'>⚪</span>
                <span style='margin-left: 10px;'>Ayarlar</span>
            </div>
        """, unsafe_allow_html=True)
    else:
        if st.button("⚪    Ayarlar", key="btn_Ayarlar", use_container_width=True):
            st.session_state.aktif_sayfa = "Ayarlar"
            st.rerun()
# --- 6. SAYFALAR ---

# ── ANALİZ PANELİ ──
if st.session_state.aktif_sayfa == "Analiz Paneli":
    st.title("🩺 Karaciğer Risk Analiz Portalı")
    st.write("Lütfen hastanın klinik laboratuvar verilerini giriniz.")

    if model:
        with st.container():
            st.markdown('<p class="section-head">Bölüm 1: Hasta Bilgileri</p>', unsafe_allow_html=True)
            hb1, hb2, hb3 = st.columns(3)
            with hb1: hasta_ad = st.text_input("Hasta Adı")
            with hb2: hasta_soyad = st.text_input("Hasta Soyadı")
            with hb3: hasta_tc = st.text_input("TC Kimlik No", max_chars=11)

            if hasta_tc and (not hasta_tc.isdigit() or len(hasta_tc) != 11):
                st.warning("TC Kimlik No 11 haneli rakamdan oluşmalıdır.")

        with st.container():
            st.markdown('<p class="section-head">Bölüm 2: Demografik ve Temel Testler</p>', unsafe_allow_html=True)
            c1, c2, c3, c4 = st.columns(4)
            with c1: age = st.number_input("Yaş", 1, 100, 30)
            with c2: gender = st.selectbox("Cinsiyet", ["Erkek", "Kadın"])
            with c3: t_bil = st.number_input("Total Bilirubin (mg/dL)", value=float(medyanlar.get('Total Bilirubin', 0.8)), step=0.1)
            with c4: d_bil = st.number_input("Direct Bilirubin (mg/dL)", value=float(medyanlar.get('Direct Bilirubin', 0.2)), step=0.1)

        st.markdown('<p class="section-head">Bölüm 3: Enzim ve Protein Paneli</p>', unsafe_allow_html=True)
        c5, c6, c7, c8, c9 = st.columns(5)
        with c5: alk = st.number_input("Alkphos", value=int(medyanlar.get('Alkphos Alkaline Phosphotase', 150)))
        with c6: sgpt = st.number_input("SGPT", value=int(medyanlar.get('Sgpt Alamine Aminotransferase', 25)))
        with c7: sgot = st.number_input("SGOT", value=int(medyanlar.get('Sgot Aspartate Aminotransferase', 30)))
        with c8: prot = st.number_input("Protein", value=float(medyanlar.get('Total Protiens', 6.8)))
        with c9: alb = st.number_input("Albumin", value=float(medyanlar.get('ALB Albumin', 3.2)))

        ag_ratio = st.number_input("A/G Ratio (Albumin/Globulin)", value=float(medyanlar.get('A/G Ratio Albumin and Globulin Ratio', 0.9)))

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Kapsamlı Analizi Başlat"):
            if not hasta_ad or not hasta_soyad or not hasta_tc:
                st.error("Lütfen hasta adı, soyadı ve TC kimlik numarasını giriniz.")
            elif not hasta_tc.isdigit() or len(hasta_tc) != 11:
                st.error("TC Kimlik No 11 haneli rakamdan oluşmalıdır.")
            else:
                gender_val = 1 if gender == "Erkek" else 0
                data = [age, gender_val, t_bil, d_bil, alk, sgpt, sgot, prot, alb, ag_ratio]
                cols = [
                    'Age of the patient', 'Gender of the patient', 'Total Bilirubin',
                    'Direct Bilirubin', 'Alkphos Alkaline Phosphotase',
                    'Sgpt Alamine Aminotransferase', 'Sgot Aspartate Aminotransferase',
                    'Total Protiens', 'ALB Albumin', 'A/G Ratio Albumin and Globulin Ratio'
                ]
                df = pd.DataFrame([data], columns=cols)
                scaled = scaler.transform(df)
                res = model.predict(scaled)
                prob = model.predict_proba(scaled)

                st.markdown("---")
                risk_skoru = prob[0][1] * 100

                res_col1, res_col2 = st.columns([1, 2])
                with res_col1:
                    if 35 <= risk_skoru <= 65:
                        st.warning("### DURUM: SINIR DEĞER")
                        st.metric("Risk Skoru", f"%{risk_skoru:.1f}")
                    elif res[0] == 1:
                        st.error("### DURUM: RİSKLİ")
                        st.metric("Risk Skoru", f"%{risk_skoru:.1f}")
                    else:
                        st.success("### DURUM: NORMAL")
                        st.metric("Sağlık Skoru", f"%{prob[0][0]*100:.1f}")
                with res_col2:
                    if 35 <= risk_skoru <= 65:
                        st.warning(
                            f"⚠️ **DOKTOR ONAYI GEREKLİ**\n\n"
                            f"Model güven oranı **%{risk_skoru:.1f}** ile sınır bölgededir "
                            f"(%35–%65 aralığı). Klinik değerlendirme yapılması önerilir."
                        )
                    else:
                        sistem_guven = prob[0][res[0]] * 100
                        st.info(
                            f"**Sistem Güven Oranı:** %{sistem_guven:.2f}\n\n"
                            f"Analiz, Random Forest Classifier modeli ile gerçekleştirilmiştir."
                        )

                # Referans karşılaştırma tablosu
                st.markdown('<p class="section-head">Değer Karşılaştırma Tablosu</p>', unsafe_allow_html=True)

                referans_sinirlar = {
                    "Total Bilirubin":  (0.2, 1.2, t_bil,   "mg/dL"),
                    "Direct Bilirubin": (0.0, 0.3, d_bil,   "mg/dL"),
                    "Alkphos":          (44,  147, alk,      "IU/L"),
                    "SGPT":             (7,   56,  sgpt,     "IU/L"),
                    "SGOT":             (10,  40,  sgot,     "IU/L"),
                    "Total Protein":    (6.0, 8.3, prot,     "g/dL"),
                    "Albumin":          (3.5, 5.0, alb,      "g/dL"),
                    "A/G Ratio":        (0.8, 2.0, ag_ratio, "—"),
                }

                tablo = []
                for test, (alt, ust, deger, birim) in referans_sinirlar.items():
                    if deger < alt:
                        durum = "⬇️ Düşük"
                    elif deger > ust:
                        durum = "⬆️ Yüksek"
                    else:
                        durum = "✅ Normal"
                    tablo.append({
                        "Test": test,
                        "Hasta Değeri": deger,
                        "Normal Alt": alt,
                        "Normal Üst": ust,
                        "Birim": birim,
                        "Durum": durum
                    })

                df_tablo = pd.DataFrame(tablo)

                def renk_durum(val):
                    if "Yüksek" in str(val) or "Düşük" in str(val):
                        return "background-color: #ffe0e0; color: #c0392b; font-weight: bold;"
                    elif "Normal" in str(val):
                        return "background-color: #e0f7e9; color: #1e8449; font-weight: bold;"
                    return ""

                st.dataframe(
                    df_tablo.style.map(renk_durum, subset=["Durum"]),
                    use_container_width=True
                )

                # Geçmişe kaydet
                if 35 <= risk_skoru <= 65:
                    sonuc_etiketi = "SINIR"
                elif res[0] == 1:
                    sonuc_etiketi = "RİSKLİ"
                else:
                    sonuc_etiketi = "NORMAL"

                st.session_state.hasta_gecmisi.append({
                    "Ad": hasta_ad,
                    "Soyad": hasta_soyad,
                    "TC": hasta_tc,
                    "Yaş": age,
                    "Cinsiyet": gender,
                    "Total Bilirubin": t_bil,
                    "Direct Bilirubin": d_bil,
                    "Alkphos": alk,
                    "SGPT": sgpt,
                    "SGOT": sgot,
                    "Protein": prot,
                    "Albumin": alb,
                    "A/G Ratio": ag_ratio,
                    "Sonuç": sonuc_etiketi,
                    "Skor": f"%{risk_skoru:.1f}"
                })
    else:
        st.warning("Model dosyaları bulunamadı.")

# ── HASTA GEÇMİŞİ ──
elif st.session_state.aktif_sayfa == "Hasta Geçmişi":
    st.title("📋 Hasta Geçmişi")
    if len(st.session_state.hasta_gecmisi) == 0:
        st.info("Henüz analiz yapılmadı. Analiz Paneli'nden bir analiz başlatın.")
    else:
        st.markdown(f"Toplam **{len(st.session_state.hasta_gecmisi)}** kayıt bulunmaktadır.")
        
        df_gecmis = pd.DataFrame(st.session_state.hasta_gecmisi)
        
        # Sütun sıralaması
        df_gecmis = df_gecmis[["Ad", "Soyad", "TC", "Yaş", "Cinsiyet", "Sonuç", "Skor"]]
        
        # Sonuca göre renkli gösterim
        def renk(val):
            if val == "RİSKLİ":
                return "background-color: #ffe0e0; color: #c0392b; font-weight: bold;"
            elif val == "NORMAL":
                return "background-color: #e0f7e9; color: #1e8449; font-weight: bold;"
            elif val == "SINIR":
                return "background-color: #fff8e1; color: #e67e22; font-weight: bold;"
            return ""
        
        st.dataframe(
            df_gecmis.style.map(renk, subset=["Sonuç"]),
            use_container_width=True
        )
        
        # İndirme ve temizleme
        col1, col2 = st.columns([1, 4])
        with col1:
            if st.button("🗑️ Geçmişi Temizle"):
                st.session_state.hasta_gecmisi = []
                st.rerun()
        with col2:
            csv = df_gecmis.to_csv(index=False).encode("utf-8")
            st.download_button("📥 CSV Olarak İndir", csv, "hasta_gecmisi.csv", "text/csv")

# ── REFERANS DEĞERLER ──
elif st.session_state.aktif_sayfa == "Referans Değerler":
    st.title("📊 Referans Değerler")

    # Genel referans tablosu
    st.markdown('<p class="section-head">Genel Referans Aralıkları</p>', unsafe_allow_html=True)
    referans = {
        "Test": ["Total Bilirubin", "Direct Bilirubin", "Alkphos", "SGPT", "SGOT", "Total Protein", "Albumin", "A/G Ratio"],
        "Normal Alt": [0.2, 0.0, 44, 7, 10, 6.0, 3.5, 0.8],
        "Normal Üst": [1.2, 0.3, 147, 56, 40, 8.3, 5.0, 2.0],
        "Birim": ["mg/dL", "mg/dL", "IU/L", "IU/L", "IU/L", "g/dL", "g/dL", "—"]
    }
    st.dataframe(pd.DataFrame(referans), use_container_width=True)

    st.markdown("---")

    # Hasta bazlı karşılaştırma
    st.markdown('<p class="section-head">Hasta Bazlı Karşılaştırma</p>', unsafe_allow_html=True)

    if len(st.session_state.hasta_gecmisi) == 0:
        st.info("Henüz analiz yapılmadı. Önce Analiz Paneli'nden bir analiz başlatın.")
    else:
        df_gecmis = pd.DataFrame(st.session_state.hasta_gecmisi)
        
        # Hasta seçimi
        hasta_listesi = df_gecmis.apply(
            lambda r: f"{r['Ad']} {r['Soyad']} (TC: {r['TC']})", axis=1
        ).tolist()
        secilen = st.selectbox("Hasta Seçin", hasta_listesi)
        idx = hasta_listesi.index(secilen)
        hasta = st.session_state.hasta_gecmisi[idx]

        # Karşılaştırma tablosu
        referans_sinirlar = {
            "Total Bilirubin":  (0.2, 1.2, hasta.get("Total Bilirubin", "-"), "mg/dL"),
            "Direct Bilirubin": (0.0, 0.3, hasta.get("Direct Bilirubin", "-"), "mg/dL"),
            "Alkphos":          (44,  147, hasta.get("Alkphos", "-"), "IU/L"),
            "SGPT":             (7,   56,  hasta.get("SGPT", "-"), "IU/L"),
            "SGOT":             (10,  40,  hasta.get("SGOT", "-"), "IU/L"),
            "Total Protein":    (6.0, 8.3, hasta.get("Protein", "-"), "g/dL"),
            "Albumin":          (3.5, 5.0, hasta.get("Albumin", "-"), "g/dL"),
            "A/G Ratio":        (0.8, 2.0, hasta.get("A/G Ratio", "-"), "—"),
        }

        tablo = []
        for test, (alt, ust, deger, birim) in referans_sinirlar.items():
            try:
                d = float(deger)
                if d < alt:
                    durum = "⬇️ Düşük"
                elif d > ust:
                    durum = "⬆️ Yüksek"
                else:
                    durum = "✅ Normal"
            except:
                durum = "❓ Veri Yok"
            tablo.append({
                "Test": test,
                "Hasta Değeri": deger,
                "Normal Alt": alt,
                "Normal Üst": ust,
                "Birim": birim,
                "Durum": durum
            })

        df_tablo = pd.DataFrame(tablo)

        def renk_durum(val):
            if "Yüksek" in str(val) or "Düşük" in str(val):
                return "background-color: #ffe0e0; color: #c0392b; font-weight: bold;"
            elif "Normal" in str(val):
                return "background-color: #e0f7e9; color: #1e8449; font-weight: bold;"
            return ""

        st.dataframe(
            df_tablo.style.map(renk_durum, subset=["Durum"]),
            use_container_width=True
        )

        st.caption(f"Seçilen hasta: {secilen} | Sonuç: {hasta.get('Sonuç', '-')}")
# ── RAPORLAR ──
elif st.session_state.aktif_sayfa == "Raporlar":
    st.title("📁 Raporlar")
    
    if len(st.session_state.hasta_gecmisi) == 0:
        st.info("Henüz rapor oluşturulmadı. Analiz yaptıktan sonra buradan görebilirsiniz.")
    else:
        df_rapor = pd.DataFrame(st.session_state.hasta_gecmisi)
        riskli = df_rapor[df_rapor["Sonuç"] == "RİSKLİ"].shape[0]
        sinir = df_rapor[df_rapor["Sonuç"] == "SINIR"].shape[0]
        normal = df_rapor[df_rapor["Sonuç"] == "NORMAL"].shape[0]
        toplam = len(df_rapor)

        # Üst metrikler
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("📊 Toplam Analiz", toplam)
        m2.metric("🔴 Riskli Hasta", riskli)
        m3.metric("🟡 Sınır Değer", sinir)
        m4.metric("🟢 Normal Hasta", normal)

        st.markdown("---")

        # Grafikler
        g1, g2 = st.columns(2)

        with g1:
            st.markdown('<p class="section-head">Riskli / Normal Dağılımı</p>', unsafe_allow_html=True)
            import plotly.express as px
            pie_df = pd.DataFrame({
                "Durum": ["Riskli", "Sınır Değer", "Normal"],
                "Sayı": [riskli, sinir, normal]
            })
            fig_pie = px.pie(
                pie_df, values="Sayı", names="Durum",
                color="Durum",
                color_discrete_map={"Riskli": "#c0392b", "Sınır Değer": "#e67e22", "Normal": "#1e8449"},
                hole=0.4
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(font=dict(size=14))
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with g2:
            st.markdown('<p class="section-head">Yaşa Göre Dağılım</p>', unsafe_allow_html=True)
            fig_bar = px.histogram(
                df_rapor, x="Yaş", color="Sonuç",
                color_discrete_map={"RİSKLİ": "#c0392b", "SINIR": "#e67e22", "NORMAL": "#1e8449"},
                barmode="group",
                nbins=10
            )
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis_title="Yaş",
                yaxis_title="Hasta Sayısı",
                legend_title="Durum"
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("---")

        # Hasta bazlı detaylı tablo
        st.markdown('<p class="section-head">Hasta Bazlı Detaylı Rapor</p>', unsafe_allow_html=True)

        def renk(val):
            if val == "RİSKLİ":
                return "background-color: #ffe0e0; color: #c0392b; font-weight: bold;"
            elif val == "NORMAL":
                return "background-color: #e0f7e9; color: #1e8449; font-weight: bold;"
            elif val == "SINIR":
                return "background-color: #fff8e1; color: #e67e22; font-weight: bold;"
            return ""

        st.dataframe(
            df_rapor.style.map(renk, subset=["Sonuç"]),
            use_container_width=True
        )

        # CSV indirme
        csv = df_rapor.to_csv(index=False).encode("utf-8")
        st.download_button("📥 CSV Olarak İndir", csv, "rapor.csv", "text/csv")

# ── AYARLAR ──
elif st.session_state.aktif_sayfa == "Ayarlar":
    st.title("⚙️ Ayarlar")
    st.markdown("### Uygulama Bilgileri")
    st.info("**HepatoVision AI** | Fırat Üniversitesi Yazılım Mühendisliği\n\nSürüm: 1.0.0 | Model: Random Forest Classifier")
    st.markdown("### Geliştirici Ekibi")
    st.write("Scrum Ekibi Lideri: Sukeyna Söğütçü")
    st.markdown("### Veri Sıfırlama")
    if st.button("🗑️ Tüm Geçmiş Verileri Sil"):
        st.session_state.hasta_gecmisi = []
        st.success("Tüm veriler silindi.")