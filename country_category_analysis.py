# Quick, Draw! -- category strengths by country
#
# Questions:
#   A. Do some countries do well in one category and poorly in another?
#   B. Do regions do better on certain categories?
#   C. Does a country do better on a food / animal / sport it knows well? (ex. kangaroo in Australia)
#
# Idea: a country's raw recognition rate in a category depends on 3 things:
#   1. how hard the words are
#   2. how good that country is at drawing overall
#   3. anything special about that country + that category  <- this is what we want
# So we fit a binomial (logistic) model with word + country first, then add country x category.
# The country x category number ("advantage") is in log-odds:
#   advantage > 0  -> country does better on that category than expected
#   advantage < 0  -> worse than expected
#   +0.20 log-odds is about 22% higher odds of being recognized
#
# Run: python country_category_analysis.py   (summary.csv has to be in the same folder)

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy import stats

# ---------------- settings ----------------
MIN_COUNTRY = 20000      # only keep countries with at least this many drawings
MIN_CELL = 300           # a country x category box needs this many drawings to show on the heatmap
MIN_WORD = 100           # for home-field words, country needs this many drawings of that word
N_TOP = 30               # how many countries on the country heatmap
N_UNEVEN = 20            # how many countries on the "most uneven" chart

# ---------------- colors ----------------
YELLOW = "#F7D234"
DARK_YELLOW = "#DBB634"
GREEN = "#48AB4D"
DARK_GREEN = "#337734"
PINK = "#E479AB"
DARK_PINK = "#D15A91"
BEIGE = "#D2CCBD"
LIGHT_GRAY = "#F2F2F2"
BLACK = "#000000"
WHITE = "#FFFFFF"

# pink = worse than expected, light gray = as expected, green = better than expected
pink_green = LinearSegmentedColormap.from_list("pink_green", [DARK_PINK, PINK, LIGHT_GRAY, GREEN, DARK_GREEN])
pink_green.set_bad(WHITE) #empty boxes show up white

plt.rcParams.update({
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
    "text.color": BLACK,
    "axes.labelcolor": BLACK,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "axes.edgecolor": BEIGE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
})

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ---------------- regions ----------------
# country code -> region (two letter ISO codes)
REGIONS = {
    "North America": "US CA MX PR GL BM",
    "Central America & Caribbean": "GT BZ SV HN NI CR PA CU JM HT DO BS BB TT AG DM GD KN LC VC AW CW SX BQ KY TC VG VI AI MS GP MQ BL MF",
    "South America": "BR AR CL CO PE VE EC BO PY UY GY SR GF FK",
    "Western Europe": "GB IE FR BE NL LU DE AT CH LI MC AD IM JE GG",
    "Northern Europe": "SE NO DK FI IS FO AX EE LV LT",
    "Southern Europe": "ES PT IT MT GR CY SM VA GI SI HR BA RS ME MK AL XK",
    "Eastern Europe": "PL CZ SK HU RO BG MD UA BY RU",
    "Middle East": "TR IL PS JO LB SY IQ IR SA AE QA KW BH OM YE",
    "North Africa": "EG LY TN DZ MA SD EH",
    "Sub-Saharan Africa": "NG GH CI SN ML BF NE TG BJ GM GN GW SL LR CV MR CM CF TD GA CG CD GQ AO ZM ZW MW MZ TZ KE UG RW BI ET ER DJ SO SS ZA NA BW LS SZ MG MU RE SC KM YT ST",
    "Central & South Asia": "IN PK BD LK NP BT MV AF KZ UZ TM KG TJ GE AM AZ MN",
    "East Asia": "CN JP KR KP TW HK MO",
    "Southeast Asia": "TH VN MY SG ID PH KH LA MM BN TL",
    "Oceania": "AU NZ PG FJ NC PF GU WS TO VU SB KI FM MH PW NR TV MP AS CK",
}
country_to_region = {}
for region, codes in REGIONS.items():
    for code in codes.split():
        country_to_region[code] = region

# ---------------- home-field words ----------------
# word -> countries where you would expect people to know it well (edit as you want)
HOME_FIELD = {
    "kangaroo": ["AU"],
    "camel": ["SA", "AE", "EG", "QA", "KW", "OM", "JO"],
    "panda": ["CN", "HK", "TW"],
    "hockey stick": ["CA", "FI", "SE"],
    "hockey puck": ["CA", "FI", "SE"],
    "baseball": ["US", "JP", "DO", "KR"],
    "baseball bat": ["US", "JP", "DO", "KR"],
    "hot dog": ["US"],
    "pizza": ["IT"],
    "The Eiffel Tower": ["FR"],
    "The Great Wall of China": ["CN", "HK", "TW"],
    "snowman": ["FI", "SE", "NO", "CA", "IS"],
    "palm tree": ["TH", "PH", "ID", "MY", "BR", "AE"],
    "pineapple": ["PH", "TH", "CR", "BR"],
    "elephant": ["IN", "TH", "LK", "KE", "ZA"],
    "lion": ["KE", "ZA", "TZ"],
    "giraffe": ["KE", "ZA", "TZ"],
    "penguin": ["AR", "CL", "NZ", "ZA"],
    "lobster": ["CA", "US"],
    "steak": ["AR", "BR", "UY"],
}


# ============================================================
# 1. load data
# ============================================================
# keep_default_na=False so Namibia ("NA") doesn't turn into a missing value
df = pd.read_csv("summary.csv", keep_default_na=False, na_values=[""])
df = df.rename(columns={"n_drawings": "n", "n_recognized": "k"}) #shorter names
df = df.dropna(subset=["countrycode"]) #drop rows with no country
df = df[df["n"] > 0]

totals = df.groupby("countrycode")["n"].sum() #total drawings per country
big_countries = totals[totals >= MIN_COUNTRY].index
df = df[df["countrycode"].isin(big_countries)].reset_index(drop=True) #only keep countries with enough drawings
df["region"] = df["countrycode"].map(country_to_region).fillna("Other")
df["rate"] = df["k"] / df["n"]

print(f"Rows: {len(df):,}  Countries: {df['countrycode'].nunique()}  Words: {df['word'].nunique()}  "
      f"Categories: {df['category'].nunique()}  Drawings: {df['n'].sum():,}")


# ============================================================
# 2. model fitting
# ============================================================
# This is the same model as
#   smf.glm("rate ~ C(word) + C(countrycode)", data=df, family=sm.families.Binomial(), var_weights=df["n"])
# but the country x category version has ~1,600 dummy columns, which is really slow in statsmodels.
# So we fit it ourselves: every group (each word, each country, ...) gets one number on the log-odds scale,
# and we keep nudging each number with a Newton step until the predicted recognitions match the real ones.

def inv_logit(x):
    return 1 / (1 + np.exp(-x)) #log-odds -> probability

def fit_model(k, n, group_columns, iterations=200):
    """k = recognized, n = drawings, group_columns = list of integer codes (one array per term).
    returns one array of estimates per term, plus the fitted log-odds for every row"""
    log_odds = np.zeros(len(k)) #start everything at 0 (50% chance)
    estimates = []
    for codes in group_columns:
        estimates.append(np.zeros(codes.max() + 1))

    for it in range(iterations):
        biggest_step = 0
        for t in range(len(group_columns)):
            codes = group_columns[t]
            p = inv_logit(log_odds)
            # sum within each group: (observed - expected) and the variance
            gradient = np.bincount(codes, weights=k - n * p, minlength=len(estimates[t]))
            curvature = np.bincount(codes, weights=n * p * (1 - p), minlength=len(estimates[t]))
            step = gradient / np.maximum(curvature, 1e-12) #newton step
            step = np.clip(step, -2, 2) #stops huge jumps when a group is 100% recognized
            estimates[t] += step
            log_odds += step[codes] #update every row in that group
            biggest_step = max(biggest_step, np.abs(step).max())
        if biggest_step < 1e-8: #converged
            break
    return estimates, log_odds

def deviance(k, n, p):
    """binomial deviance (smaller = model fits better)"""
    mu = n * p
    with np.errstate(divide="ignore", invalid="ignore"):
        part1 = np.where(k > 0, k * np.log(k / mu), 0)
        part2 = np.where(n - k > 0, (n - k) * np.log((n - k) / (n - mu)), 0)
    return 2 * np.sum(part1 + part2)

def double_center(table):
    """makes every row and every column average 0.
    (the country x category numbers are only meaningful relative to each other,
    the row average is already in the country effect and the column average in the word effects)"""
    for i in range(20):
        table = table.sub(table.mean(axis=1), axis=0)
        table = table.sub(table.mean(axis=0), axis=1)
    return table

k = df["k"].to_numpy(float)
n = df["n"].to_numpy(float)
word_codes, words = pd.factorize(df["word"]) #turns each word into a number 0,1,2,...
country_codes, countries = pd.factorize(df["countrycode"])
cell_codes, cells = pd.factorize(df["countrycode"] + "|" + df["category"]) #one code per country x category combo

# model 1: word + country
(word_est, country_est), log_odds_main = fit_model(k, n, [word_codes, country_codes])
dev_main = deviance(k, n, inv_logit(log_odds_main))

# model 2: word + country + country x category
(_, _, cell_est), log_odds_full = fit_model(k, n, [word_codes, country_codes, cell_codes])
dev_full = deviance(k, n, inv_logit(log_odds_full))


# ============================================================
# A. does a country's skill depend on the category?
# ============================================================
# F test comparing model 1 and model 2. we divide by the over-dispersion because with
# 50 million drawings a regular chi-square test calls everything significant.
n_countries = len(countries)
n_categories = df["category"].nunique()
df_interaction = len(cells) - n_countries - n_categories + 1 #extra parameters in model 2
df_resid = len(df) - (len(words) + n_countries - 1) - df_interaction
dispersion = dev_full / df_resid
F = ((dev_main - dev_full) / df_interaction) / dispersion
p_value = stats.f.sf(F, df_interaction, df_resid)
explained = (dev_main - dev_full) / dev_main

print("\n=== A. Does a country's skill depend on the category? ===")
print(f"Deviance word + country: {dev_main:,.0f}")
print(f"Deviance + country x category: {dev_full:,.0f}")
print(f"F = {F:.2f} on ({df_interaction}, {df_resid}) df, p = {p_value:.3g}, dispersion = {dispersion:.2f}")
print(f"Country x category explains {explained:.1%} of what word + country leaves unexplained")

# build the country x category table
rows = []
for i in range(len(cells)):
    country, category = cells[i].split("|")
    rows.append({"countrycode": country, "category": category, "raw_estimate": cell_est[i]})
cell_table = pd.DataFrame(rows)

wide = cell_table.pivot(index="countrycode", columns="category", values="raw_estimate")
wide = double_center(wide)

# add counts, rates and a standard error to each country x category box
df["p_fit"] = inv_logit(log_odds_full)
df["info"] = df["n"] * df["p_fit"] * (1 - df["p_fit"]) #used for the standard error
box = df.groupby(["countrycode", "category"])[["n", "k", "info"]].sum().reset_index()
box["rate"] = box["k"] / box["n"]
box["advantage"] = [wide.loc[c, cat] for c, cat in zip(box["countrycode"], box["category"])]
box["se"] = 1 / np.sqrt(box["info"])
box["z"] = box["advantage"] / box["se"] #|z| > 3 is a pretty clear effect
box["region"] = box["countrycode"].map(country_to_region).fillna("Other")
box = box.drop(columns="info")
box.to_csv("results/country_category_advantage.csv", index=False)

shown = box[box["n"] >= MIN_CELL] #only boxes with enough drawings
advantage = shown.pivot(index="countrycode", columns="category", values="advantage")

# order categories from easiest to hardest overall
category_rates = df.groupby("category")["k"].sum() / df.groupby("category")["n"].sum()
category_order = category_rates.sort_values(ascending=False).index.tolist()

print("\nBiggest strengths (z > 3):")
strengths = shown[shown["z"] > 3].sort_values("advantage", ascending=False)
print(strengths[["countrycode", "category", "rate", "advantage", "z", "n"]].head(10).round(3).to_string(index=False))
print("\nBiggest weaknesses (z < -3):")
weaknesses = shown[shown["z"] < -3].sort_values("advantage")
print(weaknesses[["countrycode", "category", "rate", "advantage", "z", "n"]].head(10).round(3).to_string(index=False))


# ============================================================
# B. regions
# ============================================================
# same model but countries grouped into regions
region_codes, regions = pd.factorize(df["region"])
region_cell_codes, region_cells = pd.factorize(df["region"] + "|" + df["category"])
(_, _, region_cell_est), _ = fit_model(k, n, [word_codes, region_codes, region_cell_codes])

rows = []
for i in range(len(region_cells)):
    region, category = region_cells[i].split("|")
    rows.append({"region": region, "category": category, "raw_estimate": region_cell_est[i]})
region_table = pd.DataFrame(rows).pivot(index="region", columns="category", values="raw_estimate")
region_table = double_center(region_table)
region_table = region_table.drop(index="Other", errors="ignore")
region_table.to_csv("results/region_category_advantage.csv")

print("\n=== B. Regions: best and worst category ===")
for region in region_table.index:
    row = region_table.loc[region]
    print(f"{region:28s} best: {row.idxmax():26s} ({row.max():+.2f})   worst: {row.idxmin():26s} ({row.min():+.2f})")


# ============================================================
# C. home-field words
# ============================================================
# for each word x country: how much better than word + country predicts?
# (one number per row, found the same way as above)
df["log_odds_main"] = log_odds_main

def row_advantage(k_row, n_row, base):
    """log-odds shift that makes expected recognized = actual recognized for one row"""
    shift = 0
    for i in range(50):
        p = inv_logit(base + shift)
        variance = n_row * p * (1 - p)
        if variance <= 0:
            break #p rounded to exactly 0 or 1, can't move any further
        step = (k_row - n_row * p) / variance
        step = max(-2, min(2, step))
        shift += step
        if abs(step) < 1e-10:
            break
    return shift

word_rows = df[df["n"] >= MIN_WORD].copy()
word_rows["word_advantage"] = [row_advantage(a, b, c) for a, b, c in
                               zip(word_rows["k"], word_rows["n"], word_rows["log_odds_main"])]

rows = []
for word, home_countries in HOME_FIELD.items():
    this_word = word_rows[word_rows["word"] == word] #every country that drew this word
    if len(this_word) == 0:
        continue #word not in the data
    percentiles = this_word["word_advantage"].rank(pct=True) * 100 #where each country ranks for this word
    for country in home_countries:
        match = this_word[this_word["countrycode"] == country]
        if len(match) == 0:
            continue #country not in the data / not enough drawings
        i = match.index[0]
        rows.append({
            "word": word,
            "countrycode": country,
            "n": int(match.loc[i, "n"]),
            "rate": match.loc[i, "rate"],
            "advantage": match.loc[i, "word_advantage"],
            "percentile": percentiles.loc[i],
            "countries_compared": len(this_word),
        })
home = pd.DataFrame(rows).sort_values("percentile", ascending=False)
home.to_csv("results/home_field_words.csv", index=False)

# if being from there doesn't matter, the percentiles should center around 50
test = stats.wilcoxon(home["percentile"] - 50)
print("\n=== C. Home-field words ===")
print(f"{len(home)} word-country pairs, median percentile = {home['percentile'].median():.0f} (50 = no advantage)")
print(f"{(home['percentile'] > 50).sum()} of {len(home)} are above 50, Wilcoxon p = {test.pvalue:.3g}")
print(home[["word", "countrycode", "n", "advantage", "percentile"]].round(2).to_string(index=False))


# ============================================================
# 4. charts
# ============================================================
def save(fig, name, note=None):
    if note: #small note under everything else on the chart
        fig.canvas.draw()
        box_inches = fig.get_tightbbox(fig.canvas.get_renderer())
        fig.text(box_inches.x0 / fig.get_figwidth(), box_inches.y0 / fig.get_figheight() - 0.01,
                 note, fontsize=8, ha="left", va="top")
    fig.savefig("figures/" + name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved figures/" + name)

def heatmap(table, title, limit, numbers=False, colorbar_label="Log-odds vs. expected"):
    fig, ax = plt.subplots(figsize=(0.75 * table.shape[1] + 3, 0.34 * table.shape[0] + 2.5))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit) #0 is always the gray middle
    image = ax.imshow(table.to_numpy(dtype=float), cmap=pink_green, norm=norm, aspect="auto")
    ax.set_xticks(range(table.shape[1]))
    ax.set_xticklabels(table.columns, rotation=40, ha="right")
    ax.set_yticks(range(table.shape[0]))
    ax.set_yticklabels(table.index)
    ax.set_xticks(np.arange(-0.5, table.shape[1]), minor=True) #white lines between boxes
    ax.set_yticks(np.arange(-0.5, table.shape[0]), minor=True)
    ax.grid(which="minor", color=WHITE, linewidth=1.5)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if numbers: #write the value in each box
        for r in range(table.shape[0]):
            for c in range(table.shape[1]):
                value = table.iat[r, c]
                if pd.notna(value):
                    ax.text(c, r, f"{value:+.2f}", ha="center", va="center", fontsize=7)
    bar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    bar.set_label(colorbar_label)
    bar.outline.set_visible(False)
    ax.set_title(title)
    return fig, ax

# --- figure 1: country x category heatmap ---
top_countries = box.groupby("countrycode")["n"].sum().sort_values(ascending=False).head(N_TOP).index
table = advantage.reindex(index=top_countries, columns=category_order)
spread = table.max(axis=1) - table.min(axis=1)
table = table.loc[spread.sort_values(ascending=False).index] #most uneven countries at the top
limit = np.nanpercentile(np.abs(table.to_numpy(dtype=float)), 98)
fig, ax = heatmap(table, f"Category strengths and weaknesses, {len(table)} countries with the most drawings", limit,
                  colorbar_label="Log-odds vs. expected\n(pink = worse, green = better)")
ax.set_xlabel("Category (easiest to hardest overall)")
save(fig, "fig1_country_category_heatmap.png",
     f"Adjusted for word difficulty and each country's overall skill. Most uneven countries at the top. "
     f"Blank = fewer than {MIN_CELL} drawings.")

# --- figure 2: region x category heatmap ---
table = region_table.reindex(columns=category_order)
spread = table.max(axis=1) - table.min(axis=1)
table = table.loc[spread.sort_values(ascending=False).index]
limit = np.nanmax(np.abs(table.to_numpy(dtype=float)))
fig, ax = heatmap(table, "Which regions draw which categories better than expected?", limit, numbers=True)
ax.set_xlabel("Category (easiest to hardest overall)")
save(fig, "fig2_region_category_heatmap.png", "+0.20 log-odds = about 22% higher odds of being recognized than expected.")

# --- figure 3: most uneven countries (worst category -> best category) ---
n_cats = shown["category"].nunique()
rows = []
for country, group in shown.groupby("countrycode"):
    if len(group) < n_cats:
        continue #skip countries missing some categories
    best = group.loc[group["advantage"].idxmax()]
    worst = group.loc[group["advantage"].idxmin()]
    rows.append({"countrycode": country,
                 "best_category": best["category"], "best": best["advantage"],
                 "worst_category": worst["category"], "worst": worst["advantage"],
                 "range": best["advantage"] - worst["advantage"]})
uneven = pd.DataFrame(rows).sort_values("range", ascending=False).head(N_UNEVEN)
uneven.to_csv("results/most_uneven_countries.csv", index=False)
uneven = uneven.iloc[::-1].reset_index(drop=True) #flip so the biggest is at the top of the chart

fig, ax = plt.subplots(figsize=(11, 0.38 * len(uneven) + 1.8))
y = np.arange(len(uneven))
ax.hlines(y, uneven["worst"], uneven["best"], color=BEIGE, linewidth=2, zorder=1) #line connecting worst and best
ax.scatter(uneven["worst"], y, s=60, color=DARK_PINK, edgecolor=WHITE, linewidth=1.5, zorder=2, label="Weakest category")
ax.scatter(uneven["best"], y, s=60, color=DARK_GREEN, edgecolor=WHITE, linewidth=1.5, zorder=2, label="Strongest category")
for i in range(len(uneven)):
    ax.text(uneven.loc[i, "worst"] - 0.015, i, uneven.loc[i, "worst_category"], ha="right", va="center", fontsize=7.5)
    ax.text(uneven.loc[i, "best"] + 0.015, i, uneven.loc[i, "best_category"], ha="left", va="center", fontsize=7.5)
ax.axvline(0, color=BEIGE, linewidth=0.8, zorder=0)
ax.set_yticks(y)
ax.set_yticklabels(uneven["countrycode"])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
pad = 0.6 * uneven["range"].max()
ax.set_xlim(uneven["worst"].min() - pad, uneven["best"].max() + pad)
ax.set_xlabel("Log-odds vs. expected")
ax.set_title(f"The {len(uneven)} most uneven countries: best vs. worst category")
ax.legend(loc="lower right", frameon=False)
save(fig, "fig3_most_uneven_countries.png", "Only countries with enough drawings in every category.")

# --- figure 4: home-field words ---
plot_home = home.sort_values("percentile").reset_index(drop=True)
labels = plot_home["word"] + " · " + plot_home["countrycode"]
colors = []
for p in plot_home["percentile"]:
    colors.append(DARK_GREEN if p >= 50 else DARK_PINK) #green = home country did better than typical

fig, ax = plt.subplots(figsize=(9, 0.28 * len(plot_home) + 1.8))
ax.axvspan(50, 103, color=LIGHT_GRAY, zorder=0) #shade the "home advantage" side
ax.axvline(50, color=BEIGE, linewidth=1, zorder=1)
ax.hlines(plot_home.index, 50, plot_home["percentile"], color=BEIGE, linewidth=2, zorder=1)
ax.scatter(plot_home["percentile"], plot_home.index, s=50, c=colors, edgecolor=WHITE, linewidth=1.5, zorder=2)
ax.set_yticks(plot_home.index)
ax.set_yticklabels(labels)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlim(-3, 103)
ax.set_ylim(-1, len(plot_home))
ax.set_xlabel("Home country's percentile among all countries for that word\n"
              "(after adjusting for word difficulty and the country's overall skill)")
ax.set_title("Do countries draw their 'own' animals, foods and sports better?")
ax.text(102, len(plot_home) - 0.4, "home advantage →", ha="right", va="center", fontsize=8)
save(fig, "fig4_home_field_words.png", f"50 = typical. Words with fewer than {MIN_WORD} drawings from that country left out.")

# --- figure 5: if a country is good at one category, is it good at the others? ---
# country skill in a category = overall country effect + that category's advantage
country_effect = pd.Series(country_est, index=countries)
skill = advantage.add(country_effect.reindex(advantage.index), axis=0).reindex(columns=category_order)
corr = skill.corr(method="spearman", min_periods=10) #rank correlation between categories
corr_no_diag = corr.copy()
for c in corr_no_diag.columns:
    corr_no_diag.loc[c, c] = np.nan #diagonal is always 1, leave it blank
fig, ax = heatmap(corr_no_diag, "If a country is good at one category, is it good at the others?", 1,
                  colorbar_label="Spearman correlation of country skill")
for r in range(len(corr)): #write correlations without the + sign
    for c in range(len(corr)):
        if r != c:
            ax.text(c, r, f"{corr.iat[r, c]:.2f}", ha="center", va="center", fontsize=7)
save(fig, "fig5_category_rank_correlation.png",
     "Green = the same countries do well in both categories; closer to 0 = rankings reshuffle between categories.")

off_diagonal = corr_no_diag.stack()
print(f"\nMedian correlation between categories: {off_diagonal.median():.2f} "
      f"(lowest: {off_diagonal.min():.2f})")
