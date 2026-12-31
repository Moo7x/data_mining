"""Pieces shared by the pages: the estimate card, the list of sources and the downloads.

The estimate is shown as a frequency ("29 in 100 cars like this"), with a picture of
the 100 cars and the typical car next to it. Studies of how people read risk figures
favour whole numbers out of 100, an icon array and a stated comparison over a bare
percentage, and a band word is only shown together with its range.
"""

import re

import altair as alt
import pandas as pd
import streamlit as st

import api

INK, PALE, ACCENT, MUTED = "#0f172a", "#e2e8f0", "#1d4ed8", "#94a3b8"
BANDS = {
    "low": ("Low", "green", ":material/check_circle:", "under 15 in 100"),
    "medium": ("Medium", "orange", ":material/error:", "15 to 39 in 100"),
    "high": ("High", "red", ":material/warning:", "40 in 100 or more"),
}
AREA_NAMES = {"lamps": "Lamps and electrics", "suspension": "Suspension", "tyres": "Tyres", "brakes": "Brakes",
              "visibility": "Windscreen, wipers, washers", "body": "Body and structure",
              "emissions": "Emissions and leaks", "steering": "Steering"}


def in_100(share):
    return round(share * 100)


def car_line(vehicle):
    details = [str(vehicle.get("fuel") or "").lower()]
    if vehicle.get("first_use_date"):
        details.append(f"first registered {str(vehicle['first_use_date'])[:4]}")
    if vehicle.get("mileage"):
        details.append(f"{int(vehicle['mileage']):,} miles")
    return " · ".join(part for part in details if part)


def icon_array(count):
    """One dot per car out of 100; the dark ones are the cars expected not to pass."""
    cells = pd.DataFrame({"position": range(100)})
    cells["column"], cells["row"] = cells["position"] % 20, cells["position"] // 20
    cells["outcome"] = ["not passing" if position < count else "passing" for position in cells["position"]]
    return (alt.Chart(cells).mark_circle(size=95, opacity=1)
            .encode(x=alt.X("column:O", axis=None), y=alt.Y("row:O", axis=None), tooltip=alt.value(None),
                    color=alt.Color("outcome:N", legend=None,
                                    scale=alt.Scale(domain=["not passing", "passing"], range=[INK, PALE])))
            .properties(width=300, height=84).configure_view(strokeWidth=0))


def area_chart(prediction):
    """Each area of the test: bar for this car, line for a typical car, both out of 100."""
    areas = pd.DataFrame(prediction["problem_areas"]).sort_values("probability", ascending=False).reset_index(drop=True)
    areas["name"] = areas["area"].map(AREA_NAMES)
    areas["this car"] = (areas["probability"] * 100).round(1)
    areas["typical car"] = (areas["typical"] * 100).round(1)
    areas["rank"] = ["top three" if index < 3 else "other" for index in areas.index]
    order = areas["name"].tolist()
    y = alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelLimit=200, ticks=False, domain=False, labelPadding=8))
    limit = float(max(areas["this car"].max(), areas["typical car"].max())) * 1.18
    x = alt.X("this car:Q", title=None, scale=alt.Scale(domain=[0, limit]), axis=None)
    tooltip = [alt.Tooltip("name:N", title="Area"), alt.Tooltip("this car:Q", format=".0f", title="This car, in 100"),
               alt.Tooltip("typical car:Q", format=".0f", title="Typical car, in 100")]
    bars = alt.Chart(areas).mark_bar(height=11, cornerRadiusEnd=3).encode(
        y=y, x=x, tooltip=tooltip,
        color=alt.Color("rank:N", legend=None, scale=alt.Scale(domain=["top three", "other"], range=[ACCENT, MUTED])))
    areas["label at"] = areas[["this car", "typical car"]].max(axis=1)      # clear of both the bar and the line
    labels = alt.Chart(areas).mark_text(align="left", dx=7, color=INK, fontSize=12).encode(
        y=y, x=alt.X("label at:Q", scale=alt.Scale(domain=[0, limit]), axis=None), text=alt.Text("this car:Q", format=".0f"))
    typical = alt.Chart(areas).mark_tick(color=INK, thickness=2, size=17).encode(
        y=y, x=alt.X("typical car:Q", scale=alt.Scale(domain=[0, limit]), axis=None), tooltip=tooltip)
    return (bars + typical + labels).properties(height=30 * len(areas)).configure_view(strokeWidth=0)


def estimate_card(prediction, vehicle=None, stacked=False):
    count, typical = in_100(prediction["fail_probability"]), in_100(prediction["average_fail_rate"])
    word, colour, icon, band_range = BANDS[prediction["risk_band"]]
    with st.container(border=True):
        if vehicle:
            st.markdown(f"**{str(vehicle.get('make', '')).title()} {str(vehicle.get('model', '')).title()}**")
            st.caption(car_line(vehicle))
        left, right = (st.container(), st.container()) if stacked else st.columns(2, gap="large")
        with left:
            st.metric("Chance of failing first time", f"{count} in 100")
            st.badge(f"{word} risk: {band_range}", icon=icon, color=colour)
            st.altair_chart(icon_array(count), width="content",
                            alt=f"100 dots, {count} of them dark: about {count} in 100 cars like this do not pass.")
            st.caption(f"About {count} of 100 cars like this one do not pass at the first attempt. "
                       f"For a typical car it is {typical} in 100.")
        with right:
            st.markdown("**Where it is most likely to fail**")
            st.altair_chart(area_chart(prediction), width="stretch",
                            alt="Chance of failing on each area of the test, for this car and for a typical car.")
            st.caption("Bar: this car, out of 100. Line: a typical car.")
        if prediction.get("factors"):
            reasons = "; ".join(f"{factor['description']} ({factor['effect']} it)" for factor in prediction["factors"])
            st.caption(f"What moved the estimate most: {reasons}.")


def with_citation_badges(text):
    """Show source ids such as [S3] as small grey labels, so they read as references and not as text."""
    return re.sub(r"\[(S?\d+)\]", r":gray-badge[\1]", text)


def downloads(actions, key):
    files = [action for action in actions if action["type"] != "case_saved" and action.get("url")]
    saved = next((action for action in actions if action["type"] == "case_saved"), None)
    if files:
        with st.container(horizontal=True):
            for action in files:
                content = api.fetch_file(action["url"])
                if not content:
                    continue
                if action["type"] == "checklist_pdf":
                    st.download_button("Download checklist", content, file_name=f"{action['case_id']}.pdf",
                                       mime="application/pdf", icon=":material/download:", type="primary",
                                       key=f"pdf-{key}-{action['case_id']}")
                else:
                    label = "Add reminder to calendar"
                    if action.get("remind_on"):
                        label = f"Add reminder for {pd.to_datetime(action['remind_on']):%d %B}".replace(" 0", " ")
                    st.download_button(label, content, file_name=f"{action['case_id']}.ics", mime="text/calendar",
                                       icon=":material/event:", key=f"ics-{key}-{action['case_id']}")
    if saved:
        st.caption(f"Saved as case {saved['case_id']}. Open it again under Saved cases.")


def sources_list(sources, expanded=False):
    """Each source by its section title, linked to the passage on GOV.UK; the id used in the text sits beside it."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=expanded, icon=":material/menu_book:"):
        for source in sources:
            label = source.get("id") or source.get("number")
            st.markdown(f":gray-badge[{label}] [{source['section']}]({source['url']})  \n:gray[{source['title']}]")
