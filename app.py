"""RealEstateIQ app. Run with:  streamlit run app.py"""
import base64
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import places
import realestate as re_iq

st.set_page_config(page_title="RealEstateIQ", page_icon="🏠", layout="wide")

THEMES = {
    "light": {"primaryColor": "#0F6B66", "backgroundColor": "#FFFFFF", "secondaryBackgroundColor": "#F1F5F4", "textColor": "#1B2B2A"},
    "dark": {"primaryColor": "#4DB6AC", "backgroundColor": "#101817", "secondaryBackgroundColor": "#1D2928", "textColor": "#E6EEED"},
}


def apply_theme():
    """Switch the whole app (tables and charts included) and reload it if the theme changed."""
    wanted = "dark" if st.session_state["dark_mode"] else "light"
    if st.get_option("theme.base") != wanted:
        st._config.set_option("theme.base", wanted)
        for key, value in THEMES[wanted].items():
            st._config.set_option(f"theme.{key}", value)
        st.rerun()


st.session_state.setdefault("dark_mode", st.get_option("theme.base") == "dark")
apply_theme()
DARK = st.session_state["dark_mode"]
BAR_COLOR, LINE_COLOR = ("#3F7F79", "#FF9B7A") if DARK else ("#A9C7C4", "#B5432A")

st.markdown("""<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.price-card {background: #0F6B66; color: #fff; border-radius: 12px; padding: 1.3rem 1.5rem; margin-bottom: 1rem;}
.price-card .label {font-size: .95rem; opacity: .9;}
.price-card .value {font-size: 2.5rem; font-weight: 700; line-height: 1.25;}
.price-card .range {font-size: 1rem; margin-top: .3rem;}
[data-testid="stMetricValue"] {font-size: 1.5rem; font-weight: 600;}

/* Governorates: one row of picture cards that scrolls sideways; the whole card is a button */
.st-key-top_areas {flex-wrap: nowrap !important; overflow-x: auto; gap: 1rem; padding: 4px 4px 12px;}
.st-key-top_areas > div {flex: 0 0 215px !important; width: 215px !important;}
.st-key-top_areas button {width: 215px; height: 240px; padding: 10px; border: 0; border-radius: 16px; align-items: flex-end;
    background-size: cover; background-position: center; transition: transform .15s;}
.st-key-top_areas button:hover {transform: translateY(-3px);}
.st-key-top_areas button:focus-visible {outline: 3px solid #4DB6AC; outline-offset: 2px;}
.st-key-top_areas button > div {width: 100%; min-height: 42px; padding: 6px 10px; border-radius: 10px; justify-content: flex-start;
    background: rgba(20, 30, 30, .62); backdrop-filter: blur(6px); color: #fff;}
.st-key-top_areas button p {font-size: .92rem; line-height: 1.25; text-align: left; color: #fff;}
.st-key-top_areas button * {white-space: normal !important; overflow: visible !important; text-overflow: clip !important; text-align: left !important;}
.st-key-top_areas button[kind="primary"] {box-shadow: 0 0 0 4px #4DB6AC;}
</style>""", unsafe_allow_html=True)

STATUS = {"completed": "Ready, resale", "completed_primary": "Ready, from the developer",
          "off_plan": "Off plan, resale", "off_plan_primary": "Off plan, from the developer"}
FURNISHED = {"NO": "Not furnished", "PARTLY": "Partly furnished", "YES": "Furnished", None: "Not stated"}
OTHER = "Other / not sure"
MIN_LISTINGS = 20          # choices with fewer listings give unreliable estimates, so they are not offered


@st.cache_resource(show_spinner="Preparing the models (only the first time, one or two minutes)...")
def load_everything():
    df = re_iq.load_listings()
    models = re_iq.get_models(df)
    df["segment"] = pd.Series(models["labels"], index=df.index).map(models["segment_names"])
    return df, models, re_iq.load_config()


def money(value):
    return f"{value / 1e6:,.1f} million EGP" if value >= 1e6 else f"{value:,.0f} EGP"


def common(series):
    counts = series.value_counts()
    return counts[counts >= MIN_LISTINGS].index.tolist()


@st.cache_data
def card_css():
    """Background pictures of the cards. To change a photo, replace the file and keep its name."""
    folder, css = Path(__file__).resolve().parent / "assets" / "areas", ""
    for _, picture, _, _ in places.CARDS:
        for ext, mime in [("jpg", "jpeg"), ("jpeg", "jpeg"), ("png", "png"), ("webp", "webp")]:
            file = folder / f"{picture}.{ext}"
            if file.exists():
                data = base64.b64encode(file.read_bytes()).decode()
                css += f'.st-key-card_{picture} button, .st-key-card_{picture} button:hover ' \
                       f'{{background-image: url("data:image/{mime};base64,{data}") !important;}}\n'
                break
    return f"<style>{css}</style>"


def choose_area(name, city, town):
    """A click on a card fills the search box and the location of the price form; a second click clears the search."""
    if st.session_state.get("search") == name:
        st.session_state["search"] = ""
        return
    st.session_state["search"] = name
    if city is None:
        st.toast(f"{name} has too few listings for a price estimate, so only the search in Explore listings changed.")
        return
    st.session_state["city"] = city
    if town:
        st.session_state[f"town_{city}"] = town


df, models, config = load_everything()

title, switch = st.columns([6, 1], vertical_alignment="center")
title.title("RealEstateIQ")
switch.toggle("Dark mode", key="dark_mode")
st.write("Estimate the sale price of a property in Egypt, and explore the listings behind the estimate.")

st.subheader("Governorates")
st.markdown(card_css(), unsafe_allow_html=True)
with st.container(horizontal=True, key="top_areas"):
    for name, picture, city, town in places.CARDS:
        st.button(name, key=f"card_{picture}", icon=":material/location_on:", on_click=choose_area, args=(name, city, town),
                  type="primary" if st.session_state.get("search") == name else "secondary")

tab_estimate, tab_explore, tab_segments, tab_model = st.tabs(
    ["Price estimate", "Explore listings", "Market segments", "About the model"])

# ---------------------------------------------------------------- Price estimate
with tab_estimate:
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.subheader("Property details")
        a, b = st.columns(2)
        types = common(df["property_type"])
        ptype = a.selectbox("Property type", types)
        same_type = df[df["property_type"] == ptype]
        city = b.selectbox("City", common(df["city"]), key="city",
                           format_func=lambda c: c.replace("Sainai", "Sinai"))
        in_city = df[df["city"] == city]
        a, b = st.columns(2)
        town = a.selectbox("Town", common(in_city["town"]) or in_city["town"].value_counts().index.tolist(),
                           key=f"town_{city}")
        in_town = in_city[in_city["town"] == town]
        district = b.selectbox("District", in_town["district"].value_counts().index.tolist() + [OTHER])
        place = in_town if district == OTHER else in_town[in_town["district"] == district]

        a, b = st.columns(2)
        area = a.number_input("Property size (m²)", min_value=21, max_value=10000,
                              value=int(same_type["area_value"].median()), step=5, key=f"area_{ptype}")
        status = b.selectbox("Status", list(STATUS), format_func=STATUS.get)
        has_rooms = ptype != "Land"
        if has_rooms:
            a, b = st.columns(2)
            bedrooms = a.selectbox("Bedrooms", range(8), index=int(same_type["bedrooms_num"].median()),
                                   format_func=lambda n: {0: "Studio", 7: "7 or more"}.get(n, str(n)), key=f"bed_{ptype}")
            bathrooms = b.selectbox("Bathrooms", range(1, 8), index=int(same_type["bathrooms_num"].median()) - 1,
                                    format_func=lambda n: "7 or more" if n == 7 else str(n), key=f"bath_{ptype}")
            a, b = st.columns(2)
            furnished = a.selectbox("Furnishing", list(FURNISHED), index=3, format_func=FURNISHED.get)
        else:
            bedrooms = bathrooms = np.nan
            furnished = None
        amenities = b.slider("Number of amenities", 0, int(df["amenities_count"].max()),
                             int(df["amenities_count"].median()), help="Pool, security, parking, garden, balcony and so on.")
        with st.expander("Listing options"):
            images = st.slider("Photos in the listing", int(df["images_count"].min()), int(df["images_count"].max()),
                               int(df["images_count"].median()))
            premium = st.checkbox("Premium listing", value=bool(df["is_premium"].median()))

    listing = {"area_value": area, "bedrooms_num": bedrooms, "bathrooms_num": bathrooms,
               "amenities_count": amenities, "images_count": images, "is_premium": int(premium),
               "lat": place["lat"].median(), "lon": place["lon"].median(), "property_type": ptype,
               "completion_status": status, "city": city, "town": town,
               "district": None if district == OTHER else district, "furnished": furnished}
    price, low, high = re_iq.predict_price(models, config, listing)
    segment = models["segment_names"][re_iq.predict_segment(models, listing, price)]

    with right:
        st.subheader("Estimate")
        st.markdown(f"""<div class="price-card"><div class="label">Estimated sale price</div>
<div class="value">{money(price)}</div>
<div class="range">Likely range: {money(low)} to {money(high)}</div></div>""", unsafe_allow_html=True)
        m1, m2 = st.columns(2)
        m1.metric("Price per m²", f"{price / area:,.0f} EGP")
        m2.metric("Closest market segment", segment, help="Segments are named after their most common city and property type.")

        lo_area, hi_area = same_type["area_value"].quantile([0.01, 0.99])
        if not lo_area <= area <= hi_area:
            st.warning(f"This area is unusual for this property type (most are between {lo_area:,.0f} and {hi_area:,.0f} m²), "
                       "so the estimate is less reliable.")
        similar = in_town[(in_town["property_type"] == ptype) & in_town["area_value"].between(area * 0.75, area * 1.25)]
        if len(similar) < 5:
            st.warning(f"{f'Only {len(similar)}' if len(similar) else 'No'} similar listings in {town}, so the estimate is less reliable.")
        if len(similar):
            st.markdown(f"**{len(similar):,} similar listings in {town}** (same type, area within 25%)")
            shown = similar[["price_egp"]].assign(million=similar["price_egp"] / 1e6)
            shown = shown[shown["million"] <= max(shown["million"].quantile(0.98), price / 1e6)]
            bars = alt.Chart(shown).mark_bar(color=BAR_COLOR).encode(
                x=alt.X("million:Q", bin=alt.Bin(maxbins=25), title="Advertised price (million EGP)"),
                y=alt.Y("count()", title="Listings", axis=alt.Axis(tickMinStep=1)),
                tooltip=[alt.Tooltip("million:Q", bin=alt.Bin(maxbins=25), title="Million EGP"), alt.Tooltip("count()", title="Listings")])
            line = alt.Chart(pd.DataFrame({"x": [price / 1e6], "t": ["Your estimate"]}))
            st.altair_chart(bars + line.mark_rule(color=LINE_COLOR, strokeWidth=2.5).encode(x="x:Q")
                            + line.mark_text(color=LINE_COLOR, align="left", dx=6, fontWeight="bold").encode(x="x:Q", y=alt.value(8), text="t:N"),
                            width="stretch", height=230)
            nearest = similar.assign(d=(similar["area_value"] - area).abs()).sort_values("d").head(8)
            st.dataframe(nearest[["district", "area_value", "bedrooms_num", "completion_status", "price_egp"]]
                         .assign(completion_status=nearest["completion_status"].map(STATUS)),
                         hide_index=True, width="stretch", column_config={
                             "district": "District", "area_value": st.column_config.NumberColumn("Area (m²)", format="%d"),
                             "bedrooms_num": st.column_config.NumberColumn("Bedrooms", format="%d"),
                             "completion_status": "Status",
                             "price_egp": st.column_config.NumberColumn("Price (EGP)", format="localized")})
    st.caption("Based on advertised prices, not final contract prices. For learning purposes only, not a professional valuation.")

# ---------------------------------------------------------------- Explore listings
PRICE_STEPS = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100, 200, 1000]          # million EGP
SIZE_STEPS = [0, 50, 75, 100, 125, 150, 175, 200, 250, 300, 400, 500, 750, 1000, 2000, 40000]        # m²


def range_slider(label, steps, unit, key):
    """Slider with uneven steps, because most listings are at the low end. The last step has no upper limit."""
    text = lambda v: f"{steps[-2]:,}+ {unit}" if v == steps[-1] else f"{v:,} {unit}"
    return st.select_slider(label, steps, value=(steps[0], steps[-1]), format_func=text, key=key)


def clear_filters():
    st.session_state.update(search="", price_range=(PRICE_STEPS[0], PRICE_STEPS[-1]),
                            size_range=(SIZE_STEPS[0], SIZE_STEPS[-1]), type_filter=[])


with tab_explore:
    a, b = st.columns(2, gap="large")
    with a:
        query = st.text_input("Search by governorate or area", key="search",
                              placeholder="Cairo, Alexandria, الجيزة, البحر الأحمر ...")
        chosen_types = st.multiselect("Property type", types, key="type_filter", placeholder="All types")
    with b:
        price_from, price_to = range_slider("Price range", PRICE_STEPS, "M EGP", "price_range")
        size_from, size_to = range_slider("Size range", SIZE_STEPS, "m²", "size_range")

    found_names, in_place = places.find_place(df, query)
    result = df[in_place & df["price_egp"].between(price_from * 1e6, price_to * 1e6) & df["area_value"].between(size_from, size_to)]
    if chosen_types:
        result = result[result["property_type"].isin(chosen_types)]

    if query.strip() and not found_names:
        st.info(f"No place called \"{query.strip()}\" in the data. Governorates available: "
                + ", ".join(g[0] for g in places.GOVERNORATES) + ".")
    elif result.empty:
        st.info("No listings match these filters. Try a wider price or size range.")
    else:
        where = ", ".join(found_names) if found_names else "all of Egypt"
        m1, m2, m3 = st.columns(3)
        m1.metric("Listings found", f"{len(result):,}", help=f"Location: {where}")
        m2.metric("Median price", money(result["price_egp"].median()))
        m3.metric("Median price per m²", f"{(result['price_egp'] / result['area_value']).median():,.0f} EGP")
        st.caption(f"Location: {where}. Click a column title to sort.")
        table = result.sort_values("price_egp")[["price_egp", "property_type", "area_value", "bedrooms_num", "city", "town",
                                                 "district", "completion_status"]]
        st.dataframe(table.assign(completion_status=table["completion_status"].map(STATUS),
                                  city=table["city"].replace("South Sainai", "South Sinai")),
                     hide_index=True, width="stretch", height=390, column_config={
                         "price_egp": st.column_config.NumberColumn("Price (EGP)", format="localized"),
                         "property_type": "Type", "area_value": st.column_config.NumberColumn("Size (m²)", format="localized"),
                         "bedrooms_num": st.column_config.NumberColumn("Bedrooms", format="%d"), "city": "Governorate",
                         "town": "Town", "district": "District", "completion_status": "Status"})
        st.map(result.sample(min(len(result), 3000), random_state=1), latitude="lat", longitude="lon", color="#0F9A92",
               size=60, height=380)
    st.button("Clear filters", on_click=clear_filters)

# ---------------------------------------------------------------- Market segments
with tab_segments:
    st.write("K-Means groups the listings into four segments by price, size, rooms, location, type and status. "
             "Each one is named after its most common city and property type (for example, \"Cairo Apartments\" also contains Giza). "
             "The segments overlap, so read them as typical groups and not as strict categories.")
    profile = df.groupby("segment").agg(
        Listings=("listing_id", "size"), price=("price_egp", "median"), area=("area_value", "median"),
        beds=("bedrooms_num", "median"), town=("town", lambda s: s.mode()[0])).sort_values("Listings", ascending=False).reset_index()
    profile["price"] /= 1e6
    st.dataframe(profile, hide_index=True, width="stretch", column_config={
        "segment": "Segment", "Listings": st.column_config.NumberColumn(format="localized"),
        "price": st.column_config.NumberColumn("Median price (million EGP)", format="%.1f"),
        "area": st.column_config.NumberColumn("Median area (m²)", format="%d"),
        "beds": st.column_config.NumberColumn("Typical bedrooms", format="%d"), "town": "Most common town"})
    colors = dict(zip(profile["segment"], ["#2A78D6", "#EB6834", "#1BAF7A", "#EDA100"]))
    st.map(df.assign(color=df["segment"].map(colors)).sample(4000, random_state=1), latitude="lat", longitude="lon",
           color="color", size=60, height=460)
    st.markdown(" &nbsp; ".join(f"<span style='color:{c}'>●</span> {s}" for s, c in colors.items()), unsafe_allow_html=True)

# ---------------------------------------------------------------- About the model
with tab_model:
    c1, c2, c3 = st.columns(3)
    c1.metric("Final model", config["winner"])
    c2.metric("Typical error (median)", f"{config['median_ape']:.0%}")
    c3.metric("R² on the test set (log price)", f"{config['test_r2_log']:.3f}")
    st.write(f"Trained on {config['n_train']:,} listings and tested on {config['n_test']:,} others. "
             f"The real price was inside the likely range for {config['test_coverage']:.0%} of the test listings.")
    summary = pd.read_csv(re_iq.ROOT / "reports/figures/tables/nb2_all_models_summary.csv")
    st.markdown("**All models, best first.** The winner has the lowest cross-validation error on the training data.")
    st.dataframe(summary[["Model", "CV RMSE (log)", "Test R² (log)", "Test R² (EGP)", "Test MAE (M EGP)", "Test RMSE (M EGP)"]],
                 hide_index=True, width="stretch", height=len(summary) * 35 + 38,
                 column_config={c: st.column_config.NumberColumn(format="%.3f") for c in
                                ["CV RMSE (log)", "Test R² (log)", "Test R² (EGP)", "Test MAE (M EGP)", "Test RMSE (M EGP)"]})
    with st.expander("Photo credits"):
        st.write("Photos of the governorates are from Wikimedia Commons, cropped to fit the cards.")
        st.dataframe(pd.read_csv(re_iq.ROOT / "assets/areas/credits.csv").drop(columns="File"), hide_index=True, width="stretch",
                     column_config={"Source": st.column_config.LinkColumn(display_text="Open")})
