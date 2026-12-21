#import "@preview/touying:0.6.1": *
#import "@preview/embiggen:0.0.1": * // LaTeX-like delimiter sizing for Typst
#import "@preview/showybox:2.0.4": showybox
#import "@preview/codly:1.3.0": * // Code highlighting for Typst
#show: codly-init
#import "@preview/codly-languages:0.1.10": * // Code highlighting for Typst
#codly(languages: codly-languages)
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node // for dags

// Fletcher bindings for touying
#let fletcher-diagram = touying-reducer.with(reduce: fletcher.diagram, cover: fletcher.hide)

#import themes.metropolis: *

#show: metropolis-theme//.with(footer: [ENSAE, Introduction course])


#set text(size: 22pt)
#set par(justify: true)
#set figure(numbering: none)
//#show math.equation: set text(font: "Latin Modern Math")
#show strong: it => text(fill: rgb("#1b7f5a"), weight: 700, it.body)
#show figure.caption: set text(size: 18pt)

#let c_control(body) = {
  set text(fill: orange)
  body
}

#let c_treated(body) = {
  set text(fill: blue)
  body
}
#let c_yellow(body) = {
  set text(fill: rgb("#9e661d"))
  body
}

#let c_target(body) = {
  set text(fill: rgb("#d800a9da"))
  body
}

#let eq(body, size: 1.1em) = {
  set align(center)
  set text(size: size)
  body
}
// define custom tables
#set table(
  fill: (x, y) => if x == 0 or y == 0 {
    gray.lighten(40%)
  },
  align: right,
)
#show table.cell.where(x: 0): strong
#show table.cell.where(y: 0): strong

// assumption box
//
//
#let my_box(title, color, body) = {
  showybox(
    title-style: (
      color: black,
      weight: "light",
      boxed-style: (
        anchor: (
          x: left,
          y: horizon,
        ),
        radius: 10pt,
      ),
    ),
    frame: (
      border-color: color.darken(50%),
      title-color: color.lighten(60%),
      body-color: color.lighten(80%),
    ),
    title: title,
    align(left, body),
  )
}

#let hyp_box(title: "Assumption", body) = {
  my_box(title, rgb("#d39e57"), body)
}


#let def_box(title: "Definition", body) = {
  my_box(title, rgb("#57b4d3"), body)
}

#show link: set text(fill: rgb("#3788d3"))

#let bibliography = bibliography("biblio.bib", style: "apa")


#slide[
  #set page(header: none, footer: none, margin: 3em)

  #text(size: 1.3em)[
    *Machine Learning for econometrics*
  ]

  When to use ML in econometrics \ Extrapolation, interpretability and residual confounding

  #set text(size: .8em, weight: "light")
  Matthieu Doutreligne
  February, 17th, 2026
]

#slide(title: "Previous sessions")[
  - Definition of machine learning through statistical learning framework

  - Definition of causal inference through potential outcomes framework

  *When do we use ML in econometrics?*
]


#outline(depth: 1)

#slide(title: "When to use ML in econometrics")[
  == 1. Generate predictions for out-of-sample data

  - Predict outcomes/expositions for new data points based on numerous predictors.

  #pause
  == 2. Interpretability of ML models

  - Understand the contribution of each predictor to the model's predictions.

  #pause
  == 3. Double Machine Learning (DML) : remove residual confounding in observational studies

  - Residual confounding in convincing designs : eg. removing pretrends in DiD.

  - Heterogeneous treatment effects (HTE). *Next sessions*
]


#set align(top)

= Out-of-sample prediction: use case

#slide(title: "Use case: Agriphyto-SNDS (Insee/Agrest/DREES)")[
  #set text(size: 19pt)
  *Causal question:* Effect of agricultural pesticide exposure (esp. during pregnancy) on agricultural workers and their children's health.

  - #c_yellow[Population: Child birth in households with an agricultural worker ($approx$ 600k births in 2008–2021).]
  - #c_treated[Intervention: Residential pesticide exposure (mean of surrounding parcel-level usage)]
  - #c_control[Control: Less-exposed households with a gradient of exposure]
  - #c_target[Outcomes: Healthcare consumption, hospitalizations & birth outcomes in *SNDS* (2008–2025).]

  -> Missing piece: Fine-grained, parcel-level pesticide exposure across all of France.

]

#slide(title: "What is the problem?")[
  #set text(size: 19pt)
  #grid(
    columns: (1fr, 1.15fr),
    gutter: 1.2em,
    align: (left + horizon, center + horizon),
    [
      - Sample of parcels thanks to surveys from the agriculture ministry (*Agreste*).
      - Only a *small portion* of parcels is surveyed.
      - *Core challenge:* how to #c_treated[*extrapolate*] pesticide usage to all *unseen* parcels?

      #v(0.8em)
      #box(
        fill: luma(245),
        inset: 0.6em,
        radius: 6pt,
        stroke: 0.5pt + luma(200),
      )[
        #set text(size: 16pt)
        *Surveyed* ($approx$ 170k) $arrow.r.long$ #c_treated[ML model $hat(f)(X)$] $arrow.r.long$ *All agricultural parcels* ($approx$ 14.4M)
      ]
    ],
    [
      // Illustration: patchwork of agricultural parcels (surveyed vs unseen)
      #let parcel(w, h, kind: "unseen", label: none) = {
        let (fill, stroke-col, txt-col) = if kind == "surveyed" {
          (rgb("#3788d3").lighten(55%), rgb("#1d5a96"), rgb("#0f355c"))
        } else {
          (luma(238), luma(165), luma(120))
        }
        rect(
          width: w,
          height: h,
          fill: fill,
          stroke: 1.1pt + stroke-col,
          radius: 3pt,
        )[
          #align(center + horizon)[
            #if label != none {
              text(size: 11pt, weight: "bold", fill: txt-col)[#label]
            }
          ]
        ]
      }
      #box(
        width: 100%,
        inset: 0.5em,
        stroke: 0.8pt + luma(210),
        radius: 8pt,
        fill: rgb("#fafaf8"),
      )[
        #grid(
          columns: (1.2fr, 0.9fr, 1.3fr, 1fr, 0.9fr),
          rows: (1.8em, 2.2em, 1.6em, 2.1em, 1.7em),
          gutter: 3.5pt,
          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, kind: "surveyed", label: $Y_i$),
          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, label: "?"),

          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, kind: "surveyed", label: $Y_i$),
          parcel(100%, 100%, label: "?"),

          parcel(100%, 100%, kind: "surveyed", label: $Y_i$),
          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, label: "?"),

          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, kind: "surveyed", label: $Y_i$),
          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, label: "?"),

          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, label: "?"),
          parcel(100%, 100%, kind: "surveyed", label: $Y_i$),
        )
        #v(0.5em)
        #set text(size: 13pt)
        #grid(
          columns: (auto, auto),
          column-gutter: 1.4em,
          align: center + horizon,
          [
            #box(
              width: 11pt,
              height: 11pt,
              fill: rgb("#3788d3").lighten(55%),
              stroke: 0.9pt + rgb("#1d5a96"),
              radius: 2pt,
            )
            #h(0.35em) Surveyed parcel ($Y_i$: observed usage, intensity of pesticide application (IFT))
          ],
          [
            #box(width: 11pt, height: 11pt, fill: luma(238), stroke: 0.9pt + luma(165), radius: 2pt)
            #h(0.35em) Unseen parcel ($Y_i$ to predict)
          ],
        )
      ]
    ],
  )
]

#slide(title: "Data: surveyed parcels by crop group and year")[
  #set text(size: 16pt)
  #let years = ("10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24")
  #let cell(val) = {
    if val == none {
      rect(
        width: 100%,
        height: 2.2em,
        fill: luma(240),
        stroke: 0.7pt + luma(180),
        radius: 3pt,
      )[#align(center + horizon)[#text(size: 10pt, fill: luma(130))[?]]]
    } else {
      rect(
        width: 100%,
        height: 2.2em,
        fill: rgb("#3788d3").lighten(55%),
        stroke: 0.9pt + rgb("#1d5a96"),
        radius: 3pt,
      )[#align(center + horizon)[#text(size: 9pt, weight: "bold", fill: rgb("#0f355c"))[#val]]]
    }
  }
  #box(
    width: 100%,
    inset: 0.6em,
    stroke: 0.8pt + luma(210),
    radius: 8pt,
    fill: rgb("#fafaf8"),
  )[
    #grid(
      columns: (6.5em, ..years.map(_ => 1fr)),
      column-gutter: 3pt,
      row-gutter: 4pt,
      align: horizon,
      // Header row
      text(size: 11pt, weight: "bold")[Crop \ Year],
      ..years.map(y => align(center)[
        #if y == "20" or y == "23" {
          text(size: 10pt, weight: "bold", fill: orange)[20#y]
        } else {
          text(size: 10pt, weight: "bold")[20#y]
        }
      ]),
      // Field crops (98,158)
      text(size: 11pt, weight: "bold")[Field crops],
      cell(none), cell("21.0k"), cell(none), cell(none), cell("21.1k"),
      cell(none), cell(none), cell("28.0k"), cell(none), cell(none),
      cell(none), cell("28.1k"), cell(none), cell(none), cell(none),
      // Vineyards (32,848)
      text(size: 11pt, weight: "bold")[Vineyards],
      cell("6.0k"), cell(none), cell(none), cell("6.7k"), cell(none),
      cell(none), cell("7.2k"), cell(none), cell(none), cell("6.8k"),
      cell(none), cell(none), cell(none), cell(none), cell("6.1k"),
      // Orchards (18,166)
      text(size: 11pt, weight: "bold")[Orchards],
      cell(none), cell(none), cell("4.0k"), cell(none), cell(none),
      cell("5.2k"), cell(none), cell(none), cell("4.5k"), cell(none),
      cell(none), cell(none), cell(none), cell(none), cell("4.5k"),
      // Vegetables (20,410)
      text(size: 11pt, weight: "bold")[Vegetables],
      cell(none), cell(none), cell(none), cell("7.2k"), cell(none),
      cell(none), cell(none), cell(none), cell("7.3k"), cell(none),
      cell(none), cell(none), cell("5.9k"), cell(none), cell(none),
    )
    #v(0.5em)
    #set text(size: 12pt)
    #grid(
      columns: (auto, auto, auto),
      column-gutter: 1.4em,
      align: center + horizon,
      [
        #box(width: 11pt, height: 11pt, fill: rgb("#3788d3").lighten(55%), stroke: 0.9pt + rgb("#1d5a96"), radius: 2pt)
        #h(0.3em) Surveyed (count of parcels)
      ],
      [
        #box(width: 11pt, height: 11pt, fill: luma(240), stroke: 0.7pt + luma(180), radius: 2pt)
        #h(0.3em) Missing (`?`): to be predicted
      ],
      text(size: 11pt, fill: orange)[*2020 / 2023*: no survey at all],
    )
  ]
  #v(0.5em)
  - *169,582* surveyed parcels across 13 waves (2010–2024).
  - Each crop group is surveyed only *every 3–4 years* $arrow$ extrapolation must generalize to both *unseen parcels* and #c_treated[*unseen years*].
]

#slide(title: "Visualizing out-of-sample predictions at scale")[
  #grid(
    columns: (1fr, 1fr),
    gutter: 1em,
    [
      #figure(
        image("img/agriphyto/carte_com_pred_avg_pond.png", width: 100%),
        caption: [Our ML predictions: commune-level surface-weighted IFT (2020).],
      )
    ],
    [
      #figure(
        image("img/agriphyto/carte_IFT_solagro_2020.png", width: 80%),
        caption: [Existing solagro (Adonis) baseline map: IFT (2020).],
      )
    ],
  )
]

#slide(title: "Step 1: Assemble training data and list the variables used")[
  #set text(size: 18pt)
  #grid(
    columns: (1.15fr, 0.85fr),
    gutter: 1em,
    [
      - *Target:* Treatment Frequency Index (*IFT*), homologated doses/ha over a crop season.
      - *Training:* $approx$ 170k surveyed parcels (Agreste, 2010–2024).
      - *Prediction:* $approx$ 14.4M parcels — 4.8M treated.
      - *Main variables:*
        1. *Parcel & crop:* 350 crop codes, area (ha), `BIO` status, parcel coordinates (x, y).
        2. *Farm structure:* UAA, labor (ETP), labels (`HVE`, `AOC`).
        3. *Pesticide sales database at the postal code level (BNVDs)*
        4. *Weather (meteo France):* 96 monthly variables (rainfall, temp., soil moisture).
    ],
    [
      #figure(
        image("img/agriphyto/dist_survey_group.png", width: 100%),
        caption: [Observed IFT distribution by crop group in surveys.],
      )
    ],
  )
]

#slide(title: "Step 2: Selecting the best model")[
  #grid(
    columns: (1.05fr, 1.15fr),
    gutter: 0.8em,
    align: (left + horizon, center + horizon),
    [
      #set text(size: 10.5pt)
      ```python
      preprocessor = make_column_transformer(
          (OrdinalEncoder(
              handle_unknown="use_encoded_value",
              unknown_value=-1,
          ), categorical_cols),
          ("passthrough", numerical_cols),
          remainder="drop",
      )
      model = Pipeline([
          ("preprocessor", preprocessor),
          ("regressor", HistGradientBoostingRegressor(
              random_state=random_state
          )),
      ])
      intern_cv = GroupKFold(n_splits=5)
      search = RandomizedSearchCV(
          model, param_distributions,
          n_iter=n_iter, cv=intern_cv,
      )
      results = cross_validate(
          search, X, y, cv=extern_splits,
          scoring=r2_scorers,
      )
      ```
    ],
    [
      #align(center + horizon)[
        #figure(
          image("img/agriphyto/pipeline_sklearn.png", width: 100%),
          caption: [scikit-learn HTML diagram (`RandomizedSearchCV`).],
        )
      ]
    ],
  )
]

#slide(title: "Validation metrics")[
  #set text(size: 19pt)
  For $n$ parcels with observed usage $y_i$ and predicted usage $hat(y)_i$ (with sample mean $dash(y) = 1/n sum_(i=1)^n y_i$):

  1. *Coefficient of determination ($R^2$)* — share of variance explained (higher is better, max 1):
    $ R^2 = 1 - (sum_(i=1)^n (y_i - hat(y)_i)^2) / (sum_(i=1)^n (y_i - dash(y))^2) $

  2. *Mean Absolute Error (MAE)* — average error in IFT units (lower is better):
    $ "MAE" = 1/n sum_(i=1)^n |y_i - hat(y)_i| $

  3. *Mean Absolute Percentage Error (MAPE)* — average relative error, in % (lower is better, computed for $y_i >= 0.1$):
    $ "MAPE" = 100/n sum_(i=1)^n |(y_i - hat(y)_i) / y_i| $
]

#slide(title: "Validation strategies & baseline comparison")[
  #set text(size: 16pt)
  #align(center)[
    #set text(size: 12pt)
    #box(width: 10pt, height: 10pt, fill: luma(220), stroke: 0.6pt + luma(170), radius: 2pt) Train
    #h(1.2em)
    #box(width: 10pt, height: 10pt, fill: rgb("#2678d1"), radius: 2pt) Test (unseen parcels)
    #h(1.2em)
    #box(width: 10pt, height: 10pt, fill: rgb("#e8642c"), radius: 2pt) Test (unseen year)
  ]
  #v(0.4em)
  #grid(
    columns: (1fr, 1fr),
    gutter: 1.4em,
    [
      #box(
        width: 100%,
        inset: 0.7em,
        radius: 6pt,
        stroke: 1pt + rgb("#2678d1"),
        fill: rgb("#f5f9fe"),
      )[
        #align(center)[#text(weight: "bold", fill: rgb("#2678d1"))[Out-of-parcel validation (unseen parcels)]]
        #v(0.4em)
        #set text(size: 11pt)
        #let pcell(test: false) = rect(
          width: 100%,
          height: 1.5em,
          radius: 2pt,
          fill: if test { rgb("#2678d1") } else { luma(220) },
          stroke: 0.6pt + if test { rgb("#1a5696") } else { luma(170) },
        )[]
        #grid(
          columns: (3.2em, ..range(5).map(_ => 1fr)),
          column-gutter: 3pt,
          row-gutter: 3pt,
          align: horizon,
          [2014], pcell(),
          pcell(test: true), pcell(),
          pcell(), pcell(),
          [2017], pcell(),
          pcell(), pcell(),
          pcell(test: true), pcell(),
          [2021], pcell(test: true),
          pcell(), pcell(),
          pcell(), pcell(),
        )
        #v(0.35em)
        #align(center)[#text(size: 10.5pt, fill: luma(80))[Same years in train & test; different parcels.]]
      ]
    ],
    [
      #uncover(2)[
        #box(
          width: 100%,
          inset: 0.7em,
          radius: 6pt,
          stroke: 1pt + rgb("#e8642c"),
          fill: rgb("#fef7f4"),
        )[
          #align(center)[#text(weight: "bold", fill: rgb("#e8642c"))[Out-of-year validation (unseen year)]]
          #v(0.4em)
          #set text(size: 11pt)
          #let ycell(test: false) = rect(
            width: 100%,
            height: 1.5em,
            radius: 2pt,
            fill: if test { rgb("#e8642c") } else { luma(220) },
            stroke: 0.6pt + if test { rgb("#b34517") } else { luma(170) },
          )[]
          #grid(
            columns: (3.2em, ..range(5).map(_ => 1fr)),
            column-gutter: 3pt,
            row-gutter: 3pt,
            align: horizon,
            [2014], ycell(),
            ycell(), ycell(),
            ycell(), ycell(),
            [2017], ycell(),
            ycell(), ycell(),
            ycell(), ycell(),
            [2021], ycell(test: true),
            ycell(test: true), ycell(test: true),
            ycell(test: true), ycell(test: true),
          )
          #v(0.35em)
          #align(center)[#text(size: 10.5pt, fill: luma(80))[Entire survey year held out (per crop group).]]
        ]
      ]
    ],
  )
  #v(0.7em)
  #align(left)[*Two models tested with these validation strategies:*]
  #v(0.2em)
  #box(
    width: 100%,
    inset: 0.6em,
    radius: 6pt,
    stroke: 0.8pt + luma(190),
    fill: luma(248),
  )[
    #grid(
      columns: (1fr, auto, 1fr),
      column-gutter: 1em,
      align: horizon,
      [
        #box(width: 12pt, height: 12pt, fill: luma(110), radius: 2pt)
        #h(0.35em) *Boosting with all features*: \
        #text(size: 13pt, fill: luma(80))[Crop, bio, coordinates, RA 2020, BNVD/BNVDs, weather (SAFRAN)]
      ],
      text(size: 14pt, weight: "bold", fill: luma(120))[vs],
      [
        #box(width: 12pt, height: 12pt, fill: luma(150), radius: 2pt, clip: true)[#place(line(
            start: (-2pt, 7pt),
            end: (7pt, -2pt),
            stroke: 1.3pt + white,
          ))#place(line(start: (-2pt, 13pt), end: (13pt, -2pt), stroke: 1.3pt + white))#place(line(
            start: (4pt, 13pt),
            end: (14pt, 3pt),
            stroke: 1.3pt + white,
          ))]
        #h(0.35em) *Solagro baseline, boosting with minimal features*: \
        #text(size: 13pt, fill: luma(80))[region, year, crop, bio only]
      ],
    )
  ]
]

#slide(title: "Step 3: Model validation, results of the outer CV loop")[
  #set text(size: 19pt)
  #grid(
    columns: (0.95fr, 1.05fr),
    gutter: 1em,
    [
      - #box(width: 10pt, height: 10pt, fill: luma(150), radius: 2pt, clip: true)[#place(line(start: (-2pt, 6pt), end: (6pt, -2pt), stroke: 1.2pt + white))#place(line(start: (-2pt, 11pt), end: (11pt, -2pt), stroke: 1.2pt + white))#place(line(start: (3pt, 11pt), end: (12pt, 2pt), stroke: 1.2pt + white))] #h(0.3em) Against the Solagro *baseline*:\ Boosting with only [region, year, crop, bio]
      - Two validation strategies:
        - #box(width: 10pt, height: 10pt, fill: rgb("#2678d1"), radius: 2pt) #h(0.3em) #text(fill: rgb("#2678d1"))[Within-year validation]\ $R^2 = 0.81$ vs $0.74$ (+9%)
        - #box(width: 10pt, height: 10pt, fill: rgb("#e8642c"), radius: 2pt) #h(0.3em) #text(fill: rgb("#e8642c"))[Out-of-year validation]\ $R^2 = 0.73$ vs $0.65$ (+12%)
      - Second strategy more realistic because it tests the model's ability to generalize to unseen years.
    ],
    [
      #figure(
        image("img/agriphyto/compare_eval_by_year_IFTTOT_cat2022_barplot.png", width: 95%),
        caption: [Full model vs Solagro baseline across surveys.],
      )
    ],
  )
]

#slide(title: "Step 4: Interpretability")[
  #grid(
    columns: (1.25fr, 0.75fr),
    gutter: 1em,
    [
      #figure(
        image("img/agriphyto/run_20261216_171452_cat2022_shap_beeswarm.png", width: 100%),
        caption: [SHAP values on test set (top 30 features).],
      )
    ],
    [
      #set text(size: 18pt)
      - *Top drivers:* Crop species (`ESPECE`), organic status (`BIO`), coordinates, parcel area, BNVD sales intensity, and summer weather (July soil moisture, June temp).

      #v(0.6em)
      #hyp_box(title: "Warning")[
        Interpretability reflects *model predictive* associations only — *not* causal effects.
      ]
    ],
  )
]

#slide(title: "Step 5: Calibration")[
  #align(center + horizon)[
    #figure(
      image(
        "img/agriphyto/run_20261216_171452_cat2022_hexbin_observed_vs_predicted_by_year_crop_group.png",
        width: 92%,
      ),
      caption: [Observed vs. predicted IFT (hexbin) by year and crop group on the test set.],
    )
  ]
]

= Motivation

#slide(title: "Setup - Estimation of the effect of a treatment when data is")[

  - Aggregated: country-level data such as employment rate, GDP...
  #only(1)[
    #figure(image("img/event_studies/aggregation_units.svg", width: 50%))
  ]

  #only((2, 3, 4, 5))[
    - Longitudinal: multiple time periods (or repeated cross-sections)...
  ]
  #only(2)[
    #figure(image("img/event_studies/multiple_time_periods.svg", width: 50%))
  ]

  #only((3, 4, 5))[
    - With multiple aggregated units: countries, firms, geographical regions...
  ]
  #only(3)[
    #figure(
      image("img/event_studies/geographic_units.png", width: 50%),
      caption: [Figure from @degli2020can],
    )
  ]

  #only((4, 5))[
    - Staggered adoption of the treatment: units adopt the policy/treatment at different times...
  ]
  #only(4)[
    #figure(image("img/event_studies/staggered_adoption.svg", width: 40%))
  ]

  #only(5)[
    This setup is known as:
    #set align(center)
    == *Panel data, event studies, longitudinal data, time-series data.*
  ]
]

#slide(title: "Examples of event studies")[
  === Archetypal questions

  - Did the new marketing campaign had an effect on the sales of a product?

  - Did the new tax policy had an effect on the consumption of a specific product?

  - Did the guidelines on the prescription of a specific drug had an effect on the practices?

  #pause
  === Modern examples

  - What is the effect of the extension of Medicaid on mortality? @miller2019medicaid

  - What is the effect of Europe’s protected area policies (_Natura 2000_) on vegetation cover and on economic activity? @grupp2023evaluation

  - Which policies achieved major carbon emission reductions? @stechemesser2024climate
]

#slide(title: "Setup: event studies are quasi-experiment")[
  #def_box(title: "Quasi-experiment")[
    A situation where the treatment is not randomly assigned by the researcher but by nature or society. #linebreak()
    It should introduce _some_ randomness in the treatment assignment: enforcing treatment exogeneity, i.e. ignorability (i.e. unconfoundedness).
  ]

  #pause
  == Other quasi-experiment designs

  - *Instrumental variables:* a variable that is correlated with the treatment but not with the outcome.

  - *Regression discontinuity design:* the treatment is assigned based on a threshold of a continuous variable.
]


= Reminder on difference-in-differences

#slide(title: "Difference-in-differences")[
  == History

  - First documented example (though not formalized): John Snow showing how cholera spread through the water in London @snow1855mode #footnote[#text(size: 15pt)[Good description: #link("https://mixtape.scunning.com/09-difference_in_differences#john-snows-cholera-hypothesis")]]

  - Modern usage introduced formally by @ashenfelter1978estimating, applied to labor economics

  #pause
  == Idea
  - Contrast the temporal effect of the treated unit with the control unit temporal effect.

  - The difference between the two differences is the treatment effect.
]

#slide(title: "Difference-in-differences")[

  #only(1)[
    == Two period of times: t=1, t=2
    #figure(image("img/pyfigures/did_setup.svg", width: 50%))
  ]
  #only((2, 3))[
    === Potential outcomes: $Y_t (d)$ where $d={0,1}$ is the treatment at period 2

    #figure(image("img/pyfigures/did_t1_factual.svg", width: 50%))
  ]
  #only(3)[
    ⚠️ $EE[Y_t (0)] = underbrace(EE[Y_t (0) |D=0], "observed") PP(D=0) + underbrace([Y_t (0) |D=1], "counterfactual") PP(D=1)$
  ]
  #only(4)[
    === Plotting all observed data
  ]
  #only((5, 6))[
    === Our target is the average treatment effect on the treated (ATT)
  ]
  #only((4, 5, 6))[

    #figure(image("img/pyfigures/did_factual.svg", width: 50%))
  ]

  #only(5)[$tau_("ATT") = EE[Y_2 (1)| D = 1] - EE [Y_2(0)| D = 1]$]

  #only(
    6,
  )[$tau_("ATT") = underbrace([Y_2 (1)| D = 1], #c_treated("treated outcome for t=2")) - underbrace(EE [Y_2(0)| D = 1], "unobserved counterfactual")$]

  #only(7)[
    === First assumption, no anticipation of the treatment

    $EE[Y_1(1)|D=1]=EE[Y_1(0)|D=1]$

    #figure(image("img/pyfigures/did_no_anticipation.svg", width: 50%))

    ie. No effect of the treatment before implementation.
  ]

  #only((8, 11))[=== Second assumption, parallel trends]
  #only(8)[
    $EE[Y_2(0) - Y_1(0) | D = 1] = EE[Y_2(0) - Y_1(0) | D = 0]$
    #figure(image("img/pyfigures/did_parallel_trends.svg", width: 50%))
  ]

  #only(9)[
    // #only(7)[#footnote[#text("⚠️ Strong assumption ! We will come back to it later.", size: 15pt)]
    $underbrace([Y_2(0) - Y_1(0) | D = 1], #c_treated("Trend(1)")) = underbrace(EE[Y_2(0) - Y_1(0) | D = 0], #c_control("Trend(0)"))$
    #figure(image("img/pyfigures/did_parallel_trends_w_coefs.svg", width: 50%))
  ]

  #only(10)[
    === Isolating target unobserved counterfactual
    $#c_target[$EE[Y_2(0) | D = 1]$] = underbrace(EE[Y_1(0) | D = 1], "unobserved counterfactual") + underbrace(EE[Y_2(0) - Y_1(0) | D = 0], #c_control("Trend(0)"))$
    #figure(image("img/pyfigures/did_parallel_trends_w_coefs.svg", width: 50%))
  ]
  #only(11)[
    $#c_target[$EE[Y_2(0) | D = 1]$]= underbrace(EE[Y_1(0) | D = 1], EE [Y_1(1)|D=1] "(no anticipation)") + EE[Y_2(0) - Y_1(0) | D = 0]$
    #figure(image("img/pyfigures/did_parallel_trends_w_coefs.svg", width: 50%))
  ]

]

#slide(title: "Identification of ATT")[

  $tau_("ATT") &= EE[Y_2(1)| D = 1] - #c_target[$EE [Y_2(0)| D = 1]$]\
  &= underbrace(EE[Y_2(1)| D = 1] - EE[Y_1(1)|D=1], #c_treated("Factual Trend(1)")) - underbrace(EE[Y_2(0)|D=0] - EE[Y_1(0)|D=0], #c_control("Trend(0)"))$
  #figure(image("img/pyfigures/did_att.svg", width: 50%))
]

#slide(title: "Estimation: link with two way fixed effect (TWFE)")[
  #eq[$Y = alpha + gamma D + lambda bb(1) (t=2) + tau_("ATT") D bb(1) (t=2)$]

  #figure(image("img/pyfigures/did_twfe.svg", width: 50%))

  ⚠️ Mechanic link: works only under parallel trends and no anticipation assumptions.
]

#slide(title: "Failure of the parallel trend assumption")[
  #only(1)[
    == Seems like the treatment decreases the outcome!
    #figure(image("img/pyfigures/did_non_parallel_trends_last_periods.svg", width: 90%))
  ]

  #only(2)[
    == Oups...
    #figure(image("img/pyfigures/did_non_parallel_trends_all_periods.svg", width: 90%))
  ]
]


#slide(title: "DID estimator for more than two time units")[

  === Target estimand: sample average treatment effect on the treated (SATT)

  #eq($tau_(text("SATT")) = 1 / (|{i \: D_i=1}|) sum_(i:D_i=1) 1 / (T-H) sum_(t=H+1)^T Y_(i t)(1) - Y_(i t)(0)$)

  === DID estimator

  #eq(
    $hat(tau_(text("DID"))) = 1 / (|{i \: D_i=1}|) sum_(i:D_i=1) [1 / (T-H) sum_(t=H+1)^T Y_(i t) - 1 / H sum_(t=1)^H Y_(i t)] - 1 / (|{i \: D_i=0}|) sum_(i:D_i=0) [1 / (T-H) sum_(t=H+1)^T Y_(i t) - 1 / H sum_(t=1)^H Y_(i t)]$,
  )

  #hyp_box[
    === No anticipation of the treatment: $Y_(i t)(0) = Y_(i t)(1) forall t = 1,..., H.$

    === Parallel trend: $EE [Y_(i t)(0, infinity) - Y_(i 1)(0, infinity)] = beta_t, t = 2,..., T.$
  ]
  See @wager2024causal for a clear proof of consistancy.
]


#slide(title: "DID: Take-away")[
  == Pros
  - Extremely common in economics and quite simple to implement.
  - Can be extended to @wager2024causal
    - more than two time periods: exact same formulation
    - staggered adoption of the treatment: a bit more complex

  #pause
  == Cons
  - Strong assumptions: parallel trends and no anticipation.
  - Does not account for heterogeneity of treatment effect over time @de2020two.

  #pause

  == Can we force robust to the parallel trend assumption?
]



= Interpretability basics

#slide(title: "Definition of interpretability")[
  - There is no formal mathematical definition of interpretability.
  - #def_box(title: [@miller2017explanation])[
      Interpretability is the degree to which a human can understand
      the cause of a decision.
    ]
  - Another definition: the degree to which a human can _consistently predict_
    the model's output.
  - In this course, interpretable and explainable are used interchangeably.
]

#slide(title: "Target objectives of interpretability")[
  High performance alone is insufficient @doshi2017towards: a single metric
  such as accuracy is an incomplete description of real-world tasks.

  - Problems are often incompletely specified
  - The _why_ matters as much as the _what_

  Interpretability helps assess:

  - *Fairness*: absence of discrimination
  - *Privacy*: protection of sensitive data
  - *Robustness*: stability to small input changes
  - *Causality*: learning causal relationships
  - *Trust*: user confidence in the system
]

= Partial dependence plots

#slide(title: "Partial Dependence Plots (PDP)")[
  - Visualize the *average effect* of one or two features on the prediction
    of a model. Introduced by Friedman (2001).
  - What they answer: how does the prediction change on average when a feature
    value changes? Is the relationship linear, monotonic, or non-linear?
  - *Global* explanation: summarizes model behavior across the entire dataset.

  Split the features into $x_S$ (of interest) and $x_C$ (remaining):

  $ hat(f)_(x_S)(x_S) = bb(E)_(x_C) [hat(f)(x_S, x_C)] = integral hat(f)(x_S, x_C) d P(x_C) $

  Interpretation: fix $x_S$, average predictions over the distribution
  of all other features.

  - Pros: intuitive, easy to explain; causal reading _for the model_ only.
  - Limits: one or two features; strong independence assumption (next slide).
]

#slide(title: "PDP: practical estimation and key assumption")[
  - Monte Carlo approximation on the training data:
    $ hat(f)_(x_S)(x_S) = 1/n sum_(i=1)^n hat(f)(x_S, x_C^((i))) $
    Procedure: grid over $x_S$ $arrow$ replace in all data points
    $arrow$ predict $arrow$ average.

  - #hyp_box(title: "Key assumption")[
      $x_S$ must be independent of $x_C$. When features are correlated,
      the PDP averages over unrealistic combinations (eg. height and weight)
      and biases feature effects.
    ]
]

= SHAP values

#slide(title: "SHAP: Shapley values for model predictions")[
  - From cooperative game theory @shapley1953value: split the "payoff"
    (the prediction) fairly among the players (the features).
  - Additive attribution:
    $ hat(f)(x) ≈ phi_0 + sum_(i=1)^d phi_i $
  - Each $phi_i$: the contribution of feature $i$ to _this_ prediction
    (a local explanation).
  - SHAP = SHapley Additive exPlanations @lundberg2017unified.
]

#slide(title: "SHAP values: formula and practice")[
  - Shapley value: average of the marginal contributions over all coalitions
    $S subset.eq F \\ {i}$:
    $
      phi_i = sum_(S subset.eq F \\ {i}) frac(|S|! (|F| - |S| - 1)!, |F|!)
      [v(union(S, {i})) - v(S)]
    $
  - Fairness axioms: efficiency, symmetry, null player, linearity.
  - Computation: exact $O(2^d)$; *Kernel SHAP*: weighted least squares on
    sampled subsets; *permutation-based SHAP*.
]

= Python hands-on

#slide(title: "To your notebooks 🧑‍💻!")[
  - url: https://github.com/strayMat/causal-ml-course/tree/main/notebooks
]

#set align(left)
#set text(size: 20pt, style: "italic")

#slide(title: "Bibliography")[
  #bibliography
]
