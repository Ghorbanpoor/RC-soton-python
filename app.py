# -*- coding: utf-8 -*-
"""
ابزار آموزشی/کنترل مقدماتی ستون بتن‌آرمه تحت N-Mx-My
هسته عددی مستقل از MATLAB؛ قابل اجرا در GitHub Codespaces با Streamlit.
هشدار: این برنامه جایگزین طراحی نهایی و کنترل کامل مبحث نهم نیست.
"""
import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(page_title="طراحی ستون بتن‌آرمه دومحوره", page_icon="🏗️", layout="wide")

st.markdown("""
<style>
html, body, [class*="css"] { direction: rtl; text-align: right; }
[data-testid="stSidebar"] { direction: rtl; }
div[data-testid="stMetric"] { direction: rtl; }
</style>
""", unsafe_allow_html=True)

st.title("طراحی مقدماتی ستون بتن‌آرمه تحت نیروی محوری و خمش دومحوره")
st.caption("محاسبات مقدماتی بر پایه سازگاری کرنش یک‌محوره و رابطه تقریبی بار محوری معادل برسـلر")

st.warning(
    "این نسخه ابزار آموزشی و کنترل اولیه است، نه نرم‌افزار تأییدشده طراحی اجرایی. "
    "ضرایب مقاومت، ضوابط لرزه‌ای، لاغری، اثرات مرتبه دوم، طول مهاری، وصله‌ها، "
    "خاموت‌گذاری و تمام جزئیات مبحث نهم باید جداگانه کنترل شوند. "
    "پیش از استفاده اجرایی، نتایج باید با متن رسمی و ویرایش موردنظر مبحث نهم و نمونه‌های معتبر تطبیق داده شوند."
)

def beta1(fc):
    # تقریب متداول بلوک تنش مستطیلی؛ دامنه 0.65 تا 0.85
    return max(0.65, min(0.85, 0.85 - 0.008 * max(fc - 28.0, 0.0)))

def steel_stress(eps, fy, Es):
    return max(-fy, min(fy, Es * eps))

def section_capacity_uniaxial(b, h, fc, fy, Es, bars, axis="x", ntheta=90, nc=120):
    """
    خروجی نقاط اسمی (P, M) برای یک مقطع مستطیلی.
    محور x: خمش حول محور x، عمق کرنش در راستای y.
    محور y: خمش حول محور y، عمق کرنش در راستای x.
    مدل بتن: بلوک مستطیلی معادل Whitney، فولاد الاستوپلاستیک.
    """
    dim = h if axis == "x" else b
    width = b if axis == "x" else h
    bb = beta1(fc)
    # مختصات میلگردها از مرکز مقطع، بر حسب میلی‌متر
    pts = []
    for x, y, area in bars:
        coord = y if axis == "x" else x
        pts.append((coord, area))
    # نقاط روی شاخه فشاری تا کششی؛ c از 5 تا 5*بعد
    cs = np.geomspace(max(5.0, dim/1000), dim*5.0, nc)
    eps_cu = 0.003
    out = []
    for c in cs:
        a = min(bb*c, dim)
        # بتن فشاری در لایه از لبه فشاری؛ لبه فشاری +dim/2
        # محور مختصات coord مثبت به سمت لبه فشاری
        y_top = dim/2
        y_block_centroid = y_top - a/2
        Cc = 0.85*fc*width*a  # N
        P = Cc
        M = Cc*y_block_centroid
        for coord, area in pts:
            # فاصله از لبه فشاری
            d = dim/2 - coord
            eps = eps_cu*(c-d)/c
            fs = steel_stress(eps, fy, Es)
            # کم کردن بتن جابجا شده توسط میلگرد در ناحیه بلوک
            force = fs*area
            if d <= a:
                force -= 0.85*fc*area
            P += force
            M += force*coord
        out.append((P/1000.0, abs(M)/1e6))  # kN, kN.m
    # شاخه‌های فشار/کشش را بر اساس P مرتب می‌کنیم
    arr = np.array(out, dtype=float)
    return arr[np.argsort(arr[:,0])]


def axial_capacity_for_eccentricity(curve, eccentricity_mm):
    """
    ظرفیت محوری اسمی متناظر با خروج از مرکزیت e=M/P از منحنی یک‌محوره.
    منحنی ورودی P[kN], M[kN.m] است؛ خروجی Pn[kN].
    """
    p = curve[:, 0]
    m = curve[:, 1]
    valid = p > 1e-6
    p, m = p[valid], m[valid]
    if len(p) < 3:
        return None
    e_curve = m * 1000.0 / p  # mm
    order = np.argsort(e_curve)
    e_curve, p = e_curve[order], p[order]
    # در صورت چندشاخه بودن، بیشترین ظرفیت محوری متناظر انتخاب می‌شود.
    if eccentricity_mm < e_curve.min() or eccentricity_mm > e_curve.max():
        return None
    near = np.where(np.abs(e_curve - eccentricity_mm) < 1e-8)[0]
    if len(near):
        return float(np.max(p[near]))
    return float(np.interp(eccentricity_mm, e_curve, p))

def interp_moment_at_p(curve, pu):
    # بیشترین M روی منحنی برای P نزدیک به مقدار هدف
    p = curve[:,0]; m = curve[:,1]
    # مرتب‌سازی و حذف مقادیر تکراری P
    order = np.argsort(p)
    p, m = p[order], m[order]
    unique_p, inv = np.unique(np.round(p, 6), return_inverse=True)
    max_m = np.zeros_like(unique_p)
    for i, val in enumerate(m):
        max_m[inv[i]] = max(max_m[inv[i]], val)
    if pu < unique_p.min() or pu > unique_p.max():
        return None
    return float(np.interp(pu, unique_p, max_m))

with st.sidebar:
    st.header("۱) هندسه و مصالح")
    shape = st.selectbox("شکل مقطع", ["مستطیلی", "مربعی"])
    b = st.number_input("عرض مقطع b (mm)", 200, 1500, 400, 10)
    h = b if shape == "مربعی" else st.number_input("ارتفاع مقطع h (mm)", 200, 1500, 500, 10)
    cover = st.number_input("فاصله مرکز میلگرد گوشه تا سطح بتن (mm)", 30, 120, 55, 5)
    fc = st.number_input("مقاومت فشاری بتن f'c (MPa)", 15.0, 80.0, 30.0, 1.0)
    fy = st.number_input("تنش تسلیم میلگرد fy (MPa)", 300.0, 600.0, 400.0, 10.0)
    Es = st.number_input("مدول الاستیسیته فولاد Es (MPa)", 180000.0, 220000.0, 200000.0, 5000.0)
    st.header("۲) آرماتور طولی")
    n_face_x = st.number_input("تعداد میلگرد در هر ردیف افقی", 2, 10, 3, 1)
    n_face_y = st.number_input("تعداد میلگرد در هر ردیف عمودی", 2, 10, 4, 1)
    db = st.number_input("قطر میلگرد طولی (mm)", 12, 40, 20, 2)
    phi = st.number_input("ضریب کاهش مقاومت φ (ورودی کاربر)", 0.50, 0.90, 0.65, 0.01)
    st.caption("φ ثابت صرفاً برای کنترل مقدماتی است؛ مقدار واقعی تابع حالت کرنشی و ضوابط آیین‌نامه است.")

with st.sidebar:
    st.header("۳) بارهای طراحی")
    Pu = st.number_input("نیروی محوری فشاری Pu (kN)", 0.0, 50000.0, 1500.0, 50.0)
    Mux = st.number_input("لنگر طراحی حول محور X، Mux (kN.m)", 0.0, 10000.0, 150.0, 5.0)
    Muy = st.number_input("لنگر طراحی حول محور Y، Muy (kN.m)", 0.0, 10000.0, 100.0, 5.0)
    st.header("۴) کنترل‌های تکمیلی")
    L = st.number_input("طول آزاد ستون (m)", 1.0, 15.0, 3.0, 0.1)
    Kx = st.number_input("ضریب طول مؤثر Kx", 0.5, 2.5, 1.0, 0.05)
    Ky = st.number_input("ضریب طول مؤثر Ky", 0.5, 2.5, 1.0, 0.05)

# تولید شبکه میلگرد محیطی، بدون تکرار گوشه‌ها
As_bar = math.pi*db**2/4.0
xs = np.linspace(-b/2+cover, b/2-cover, int(n_face_x))
ys = np.linspace(-h/2+cover, h/2-cover, int(n_face_y))
bar_coords = []
for x in xs:
    bar_coords.append((x, ys[0], As_bar))
    if abs(ys[-1]-ys[0]) > 1e-8:
        bar_coords.append((x, ys[-1], As_bar))
for y in ys[1:-1]:
    bar_coords.append((xs[0], y, As_bar))
    if abs(xs[-1]-xs[0]) > 1e-8:
        bar_coords.append((xs[-1], y, As_bar))
bars = bar_coords
Ast = len(bars)*As_bar
Ag = b*h
rho = Ast/Ag

col1, col2, col3, col4 = st.columns(4)
col1.metric("تعداد میلگرد", f"{len(bars)}")
col2.metric("سطح فولاد طولی", f"{Ast:.0f} mm²")
col3.metric("درصد آرماتور", f"{100*rho:.2f}%")
col4.metric("نسبت ابعاد مقطع", f"{b} × {h} mm")

# نمایش مقطع
fig_sec = go.Figure()
fig_sec.add_shape(type="rect", x0=-b/2, y0=-h/2, x1=b/2, y1=h/2,
                  line=dict(width=3, color="#333"), fillcolor="rgba(180,180,180,0.12)")
for x,y,a in bars:
    fig_sec.add_trace(go.Scatter(x=[x], y=[y], mode="markers",
        marker=dict(size=max(7, db*0.65), color="#c0392b", line=dict(color="#7b241c",width=1)),
        showlegend=False, hovertemplate=f"x={x:.0f} mm<br>y={y:.0f} mm<extra></extra>"))
fig_sec.update_layout(title="آرایش شماتیک میلگردهای طولی", xaxis_title="x (mm)", yaxis_title="y (mm)",
                      yaxis_scaleanchor="x", height=380, margin=dict(l=20,r=20,t=45,b=20))
st.plotly_chart(fig_sec, use_container_width=True)

# منحنی‌های یک‌محوره
cx = section_capacity_uniaxial(b,h,fc,fy,Es,bars,"x")
cy = section_capacity_uniaxial(b,h,fc,fy,Es,bars,"y")
P0 = 0.85*fc*(Ag-Ast) + fy*Ast
P0 = P0/1000.0
P0_design = phi*P0

# تخمین ظرفیت محوری در هر راستا با فرض خروج از مرکزیت e=M/Pu
# از منحنی یک‌محوره، نقطه متناظر با تقاضای لنگر در بار محوری موردنظر استخراج می‌شود.
Mx_nom_at_p = interp_moment_at_p(cx, Pu) if Pu > 0 else None
My_nom_at_p = interp_moment_at_p(cy, Pu) if Pu > 0 else None
Mx_design = phi*Mx_nom_at_p if Mx_nom_at_p is not None else None
My_design = phi*My_nom_at_p if My_nom_at_p is not None else None

st.subheader("نتایج کنترل مقدماتی")
c1,c2,c3 = st.columns(3)
c1.metric("ظرفیت محوری اسمی تقریبی P₀", f"{P0:,.0f} kN")
c2.metric("ظرفیت محوری طراحی تقریبی φP₀", f"{P0_design:,.0f} kN")
c3.metric("درصد آرماتور طولی", f"{100*rho:.2f}%")

issues=[]
if rho < 0.01 or rho > 0.08:
    issues.append("درصد آرماتور خارج از بازه عمومی ۱ تا ۸ درصد است؛ ضابطه دقیق عضو و شرایط لرزه‌ای بررسی شود.")
if Pu >= P0_design:
    issues.append("نیروی محوری از ظرفیت محوری طراحی تقریبی بیشتر یا مساوی است.")
if Mx_design is None or My_design is None:
    issues.append("نیروی محوری در محدوده منحنی محاسبه‌شده قرار نگرفت؛ ظرفیت خمشی یک‌محوره قابل استخراج نیست.")
if Pu <= 0:
    issues.append("این نسخه برای نیروی محوری فشاری طراحی شده است؛ کشش محوری پوشش داده نشده.")

interaction = None
Pn_bresler = None
phiPn_bresler = None
if Pu > 0:
    ex_mm = (Mux / Pu) * 1000.0
    ey_mm = (Muy / Pu) * 1000.0
    Pnx = axial_capacity_for_eccentricity(cx, ex_mm) if Mux > 0 else P0
    Pny = axial_capacity_for_eccentricity(cy, ey_mm) if Muy > 0 else P0
    if Pnx is not None and Pny is not None and P0 > 0:
        denom = 1.0/Pnx + 1.0/Pny - 1.0/P0
        if denom > 0:
            Pn_bresler = 1.0/denom
            phiPn_bresler = phi*Pn_bresler
            interaction = Pu/phiPn_bresler
            st.subheader("کنترل تقریبی دومحوره به روش بار محوری معادل برسـلر")
            r1,r2,r3,r4 = st.columns(4)
            r1.metric("خروج از مرکزیت X", f"{ex_mm:.1f} mm")
            r2.metric("خروج از مرکزیت Y", f"{ey_mm:.1f} mm")
            r3.metric("ظرفیت طراحی φPn", f"{phiPn_bresler:,.1f} kN")
            r4.metric("نسبت تقاضا به ظرفیت", f"{interaction:.3f}")
            if interaction <= 1.0:
                st.success("بر اساس رابطه تقریبی برسـلر و ضریب φ ورودی، تقاضای محوری در محدوده ظرفیت برآوردی است.")
            else:
                st.error("بر اساس رابطه تقریبی برسـلر، ظرفیت برآوردی کافی نیست؛ مقطع یا آرماتور بازنگری شود.")
    else:
        st.info("خروج از مرکزیت بار خارج از محدوده منحنی محاسبه‌شده است؛ ظرفیت برسـلر قابل استخراج نیست.")
else:
    st.info("این نسخه برای نیروی محوری فشاری مثبت طراحی شده است.")

if issues:
    for item in issues:
        st.warning(item)

# نمودارهای اندرکنش یک‌محوره
fig = go.Figure()
fig.add_trace(go.Scatter(x=cx[:,1], y=cx[:,0], mode="lines", name="خمش حول X"))
fig.add_trace(go.Scatter(x=cy[:,1], y=cy[:,0], mode="lines", name="خمش حول Y", line=dict(dash="dash")))
fig.add_hline(y=Pu, line_dash="dot", annotation_text="Pu")
fig.update_layout(title="منحنی‌های تقریبی اندرکنش یک‌محوره P-M",
                  xaxis_title="لنگر اسمی (kN.m)", yaxis_title="نیروی محوری اسمی (kN)",
                  height=480, margin=dict(l=20,r=20,t=50,b=20))
st.plotly_chart(fig, use_container_width=True)

# سطح تقریبی سه‌بعدی: ساخت از نقاط ظرفیت خمشی یک‌محوره و ترکیب بیضوی نمایشی
# صرفاً نمایش مفهومی؛ سطح سه‌بعدی آیین‌نامه‌ای واقعی نیست.
pvals = np.linspace(max(0, min(cx[:,0].min(), cy[:,0].min())), min(cx[:,0].max(),cy[:,0].max()), 35)
mxvals=[]; myvals=[]; validp=[]
for p in pvals:
    ax=interp_moment_at_p(cx,p); ay=interp_moment_at_p(cy,p)
    if ax is not None and ay is not None and ax>0 and ay>0:
        validp.append(p); mxvals.append(phi*ax); myvals.append(phi*ay)
if len(validp)>2:
    theta=np.linspace(0,2*np.pi,80)
    Pgrid,Tgrid=np.meshgrid(validp,theta)
    MX=np.zeros_like(Pgrid); MY=np.zeros_like(Pgrid)
    for j,(ax,ay) in enumerate(zip(mxvals,myvals)):
        MX[:,j]=ax*np.cos(theta)
        MY[:,j]=ay*np.sin(theta)
    fig3=go.Figure(data=[go.Surface(x=MX,y=MY,z=Pgrid,colorscale="Viridis",opacity=0.85,
                                   colorbar=dict(title="Pu (kN)"))])
    fig3.update_layout(title="سطح نمایشی تقریبی P–Mx–My (برای درک رفتار، نه کنترل نهایی)",
                       scene=dict(xaxis_title="Mx (kN.m)",yaxis_title="My (kN.m)",zaxis_title="P (kN)"),
                       height=600, margin=dict(l=0,r=0,t=50,b=0))
    st.plotly_chart(fig3,use_container_width=True)

# گزارش داده‌ها
report = pd.DataFrame([
    ["شکل مقطع", shape], ["b (mm)", b], ["h (mm)", h], ["fc (MPa)", fc],
    ["fy (MPa)", fy], ["Es (MPa)", Es], ["تعداد میلگرد", len(bars)],
    ["قطر میلگرد (mm)", db], ["Ast (mm²)", round(Ast,2)], ["درصد فولاد (%)", round(100*rho,3)],
    ["Pu (kN)", Pu], ["Mux (kN.m)", Mux], ["Muy (kN.m)", Muy],
    ["φ واردشده", phi], ["P0 اسمی تقریبی (kN)", round(P0,2)],
    ["Mux ظرفیت طراحی برآوردی در Pu (kN.m)", None if Mx_design is None else round(Mx_design,2)],
    ["Muy ظرفیت طراحی برآوردی در Pu (kN.m)", None if My_design is None else round(My_design,2)],
    ["ظرفیت محوری طراحی برسـلر (kN)", None if phiPn_bresler is None else round(phiPn_bresler,2)],
    ["نسبت تقاضا به ظرفیت برسـلر", None if interaction is None else round(interaction,4)]
], columns=["پارامتر", "مقدار"])
st.subheader("گزارش ورودی و خروجی")
st.dataframe(report, use_container_width=True, hide_index=True)
st.download_button("دریافت گزارش محاسبات (CSV)", report.to_csv(index=False).encode("utf-8-sig"),
                   file_name="column_design_report.csv", mime="text/csv")

with st.expander("فرضیات و محدودیت‌های محاسباتی"):
    st.markdown("""
    - مقطع در این نسخه مستطیلی/مربعی است.
    - توزیع کرنش در عمق مقطع خطی فرض شده است.
    - بلوک تنش فشاری بتن با ضریب ۰٫۸۵ و β1 تقریبی مدل شده است.
    - فولاد با مدل الاستوپلاستیک دوخطی و تنش محدود به ±fy مدل شده است.
    - منحنی‌های P-M حول هر محور جداگانه محاسبه می‌شوند.
    - کنترل دومحوره از رابطه بار محوری معادل برسـلر با ظرفیت‌های تک‌محوره متناظر با خروج از مرکزیت‌ها استفاده می‌کند؛ این روش تقریبی است و جایگزین کنترل کامل سطح اندرکنش نیست.
    - سطح سه‌بعدی نمایش‌داده‌شده، بیضویِ بازسازی‌شده از ظرفیت‌های یک‌محوره است و سطح اندرکنش واقعی نیست.
    - کنترل لاغری و اثرات مرتبه دوم در این نسخه انجام نمی‌شود.
    - برای طراحی اجرایی باید تمام بندهای مرتبط و ضرایب مبحث نهمِ ویرایش مصوب پروژه اعمال و با نمونه‌های مرجع اعتبارسنجی شوند.
    """)
