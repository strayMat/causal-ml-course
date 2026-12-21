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



#slide(title: "When to use ML in econometrics")[
  == 1. Generate predictions for out-of-sample data

  - Predict outcomes/expositions for new data points based on numerous predictors.

  #pause
  == 2. Interpretability of ML models

  - Understand the contribution of each predictor to the model's predictions.

  #pause
  == 3. Double Machine Learning (DML) :

  - Residual confounding in convincing designs : \
    - eg. conditional parallel trends in event studies. *Today*

  - Heterogeneous treatment effects (HTE). *Next sessions*
]

#outline(depth: 1)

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
        image("img/practical_ml_usage/carte_com_pred_avg_pond.png", width: 100%),
        caption: [Our ML predictions: commune-level surface-weighted IFT (2020).],
      )
    ],
    [
      #figure(
        image("img/practical_ml_usage/carte_IFT_solagro_2020.png", width: 80%),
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
        image("img/practical_ml_usage/dist_survey_group.png", width: 100%),
        caption: [Observed IFT distribution by crop group in surveys.],
      )
    ],
  )
]

#slide(title: "Step 2: Define the pipeline and select the best model")[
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
          image("img/practical_ml_usage/pipeline_sklearn.png", width: 100%),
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

  #pause
  2. *Mean Absolute Error (MAE)* — average error in IFT units (lower is better):
    $ "MAE" = 1/n sum_(i=1)^n |y_i - hat(y)_i| $

  #pause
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
        image("img/practical_ml_usage/compare_eval_by_year_IFTTOT_cat2022_barplot.png", width: 95%),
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
        image("img/practical_ml_usage/run_20261216_171452_cat2022_shap_beeswarm.png", width: 100%),
        caption: [SHAP values on test set (top 30 features).],
      )
    ],
    [
      #set text(size: 18pt)
      - *Top drivers:* Crop species (`ESPECE`), organic status (`BIO`), coordinates, parcel area, BNVD sales intensity, and summer weather (July soil moisture, June temp)
      *🚀 Quite reasonable!*

      #v(0.6em)
      #hyp_box(title: "Warning")[
        Interpretability reflects *model predictive* associations only — *not* causal effects.
      ]

      #v(0.4em)
      #text(size: 15pt)[#link(<annex-interpretability>)[Details on interpretability, PDP & SHAP in annex $arrow.r$]]
    ],
  )
]

#slide(title: "Step 5 - calibration: Why it matters")[
  #set text(size: 18pt)
  #grid(
    columns: (1.25fr, 0.85fr),
    gutter: 1.2em,
    align: (left + horizon, center + horizon),
    [
      - *Calibration:* predicted values should match observed values on average across the whole range:
        $ EE[Y | hat(Y) = y] = y $
      - *Common ML pitfall (regression to the mean):* tree ensembles & regularized models shrink extreme predictions toward the mean:
        - Low values are *over-predicted*; high values are *under-predicted*.
      - *Why it matters for econometrics:*
        - Good $R^2$ can hide severe bias in the tails (e.g. high-exposure parcels).

        - Happens when the distribution is not normal or with  heteroscedastic variance: see #link("https://scikit-learn.org/stable/auto_examples/linear_model/plot_poisson_regression_non_normal_loss.html")[`scikit-learn`: Poisson regression with non-normal loss]
    ],
    [
      #figure(
        image("img/pyfigures/calibration_illustration.svg", width: 100%),
      )
    ],
  )
]

#slide(title: "Step 5 -Calibration in classification")[
  #set text(size: 17pt)
  #grid(
    columns: (0.95fr, 1.15fr),
    gutter: 1.2em,
    align: (left + horizon, center + horizon),
    [
      - For a *classifier*, calibration means predicted probabilities match observed frequencies:
        $ PP(Y = 1 | hat(p)(X) = p) = p $
      - *Common failure modes:*
        - *Logistic regression* (log-loss): usually well calibrated.
        - *SVC / Random forest*: S-shaped curve (under-confident; probabilities pushed away from 0 and 1).
        - *Naive Bayes*: inverse S-shape (over-confident; probabilities pushed toward 0 and 1).
      - *Fix:* `CalibratedClassifierCV` (Platt scaling / sigmoid or isotonic regression).
      - #link("https://scikit-learn.org/stable/modules/calibration.html")[`scikit-learn`: probability calibration]
    ],
    [
      #figure(
        image("img/practical_ml_usage/sphx_glr_plot_compare_calibration_001.png", width: 88%),
        caption: [Reliability diagram & predicted probability histograms (source: scikit-learn).],
      )
    ],
  )
]

#slide(title: "Step 5 - Calibration issue on real data")[
  #set text(size: 17pt)
  #figure(
    image(
      "img/practical_ml_usage/eval_by_year_full_model_unseen_year_hexbin.png",
      width: 100%,
    ),
    caption: [Observed vs. predicted IFT (hexbin) in the out-of-year evaluation.],
  )
  #v(0.2em)
  - *Poorly calibrated pairs:* *2016 / 2019 / 2024 Vineyards (VITI)* (flat cloud, severe compression toward the mean — over-predicting low IFT, under-predicting high IFT) and *2022 Vegetables (LEG)* (strong under-prediction at high IFT).
]

#slide(title: "Step 5 - Calibration : Potential solutions")[
  #set text(size: 17pt)
  #set par(justify: false)
  #grid(
    columns: (1fr, 1.1fr),
    gutter: 1.2em,
    align: (left + horizon, center + horizon),
    [
      - *1. Recalibration:* fit a post-hoc mapping $g(hat(Y)) approx Y$ on a held-out split (linear rescaling or isotonic regression) without retraining.
        - #link(
            "https://scikit-learn.org/stable/modules/generated/sklearn.calibration.calibration_curve.html",
          )[`scikit-learn`: calibration curve]

      #v(0.6em)
      #uncover(2)[
        - *2. Quantile regression:* predict conditional quantiles $Q_tau (Y | X)$ using the pinball loss instead of only $EE[Y | X]$.
          - #link(
              "https://scikit-learn.org/stable/auto_examples/linear_model/plot_quantile_regression.html",
            )[`scikit-learn`: quantile regression]
        #v(0.3em)
        #set text(size: 10pt)
        ```python
        models = {
            q: HistGradientBoostingRegressor(
                loss="quantile", quantile=q
            ).fit(X_train, y_train)
            for q in [0.05, 0.5, 0.95]
        }
        ```
      ]
    ],
    [
      #only(1)[
        #figure(
          image("img/practical_ml_usage/sphx_glr_plot_calibration_curve_001.png", width: 100%),
          caption: [Recalibration of Naive Bayes (source: scikit-learn).],
        )
      ]
      #only(2)[
        #figure(
          image("img/practical_ml_usage/sphx_glr_plot_quantile_regression_002.png", width: 100%),
          caption: [Quantile regression intervals (source: scikit-learn).],
        )
      ]
    ],
  )
]

#slide(title: "Recap: the main steps of a good ML project")[
  #set text(size: 14pt)
  #let step-card(emoji, num, title, desc, color) = {
    box(
      width: 100%,
      fill: color.lighten(85%),
      stroke: 1pt + color,
      radius: 6pt,
      inset: 8pt,
    )[
      #align(center)[
        #text(size: 28pt)[#emoji]
        #v(0.3em)
        #text(fill: color.darken(30%), size: 15pt)[*#num. #title*]#linebreak()
        #desc
      ]
    ]
  }
  #grid(
    columns: (1fr, 1fr, 1fr),
    gutter: 0.6em,
    row-gutter: 0.6em,
    step-card("📊", 1, "Assemble", [Data, variables, and exploratory data analysis], rgb("#2678d1")),
    step-card("🔍", 2, "Build the pipeline", [Select the best model], rgb("#e8642c")),
    step-card("✅", 3, "Validate", [Outer CV loop and selected model against a baseline], rgb("#3a9d5d")),

    step-card("📈", 4, "Learning curve", [Does more data help?], rgb("#9b59b6")),
    step-card("💡", 5, "Interpret", [Do the model mechanisms make sense?], rgb("#d39e57")),
    step-card("🎯", 6, "Calibration", [Test distributional properties of the prediction values.], rgb("#57b4d3")),
  )
  #v(0.6em)
  #text(size: 20pt, fill: rgb("#000000"))[
    Steps 4–6 are *diagnosis steps*.\
    Helper library: #link("https://docs.skore.probabl.ai/stable/")[`skore`] for model evaluation & diagnosis.
  ]
]

= Conditional parallel trends

#slide(title: "Event studies - Original motivation")[

  === Estimation of the effect of a treatment when data is

  #grid(
    columns: (1fr, 1fr),
    gutter: 1.5em,
    align: (left + horizon, center + horizon),
    [
      #only((1, 2, 3, 4))[
        - *Longitudinal*: multiple time periods (or repeated cross-sections)...
      ]
      #only((2, 3, 4))[
        - *Cohorts of treated units*: geographical areas, practitioner's patients...
      ]
      #only((3, 4))[
        - *Multiple aggregated units*: countries, firms, geographical regions...
      ]
      #only(4)[
        - *Staggered adoption* of the treatment: units adopt the policy/treatment at different times...
      ]
    ],
    [
      #only(1)[
        #figure(image("img/practical_ml_usage/multiple_time_periods.svg", width: 100%))
      ]
      #only(2)[
        #figure(image("img/practical_ml_usage/aggregation_units.svg", width: 100%))
      ]
      #only(3)[
        #figure(
          image("img/practical_ml_usage/geographic_units.png", width: 100%),
          caption: [Figure from @degli2020can],
        )
      ]
      #only(4)[
        #figure(image("img/practical_ml_usage/staggered_adoption.svg", width: 100%))
      ]
    ],
  )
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

#slide(title: "Event studies: most used methods in applied economics")[
  #grid(
    columns: (1fr, 2fr),
    gutter: 1.5em,
    align: (left + horizon, center + horizon),
    [
      #set text(size: 16pt)
      The credibility revolutions @goldsmithpinkham2024tracking \
      Share of papers by methods in 31,500 NBER working papers across\
      - #text(fill: rgb("#2ca02c"), weight: "bold")[Applied micro],\
      - #text(fill: rgb("#ff7f0e"), weight: "bold")[Finance],\

      - #text(fill: rgb("#1f77b4"), weight: "bold")[Macro / Others]

      DiD 35% in applied micro and growing in 2025.
    ],
    [
      #image("img/practical_ml_usage/goldsmith_pinkham_fig4.png", width: 88%)
    ],
  )
]

#heading(depth: 1, outlined: false)[Reminder on difference-in-differences]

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
    - staggered adoption of the treatment: see also @callaway2021difference

  #pause
  == Cons
  - Main assumptions: parallel trends and no anticipation.
  - Need adjustment for robustness to heterogeneity of treatment effect over time @de2020two.

  #pause

  == Can we enforce the parallel trend assumption?
]

#slide(title: "Conditional parallel trends")[
  #set text(size: 17pt)
  #set par(justify: false)

  *Intuition:* When treated and control units have different trends driven by observed covariates $X_i$ (a vector), raw parallel trends fail.\ We *residualize* the outcome to strip out the trend predicted by $X_i$ before running DiD.

  *Procedure (3 steps):*
  1. Estimate the untreated outcome $hat(m)(X_i, t) approx EE[Y_(i t) | X_i, t, D_(i t) = 0]$ (OLS or ML).
  2. Compute *individual residuals* $tilde(Y)_(i t) = Y_(i t) - hat(m)(X_i, t)$.
  3. Apply the DiD / event-study estimator on $tilde(Y)_(i t)$ instead of $Y_(i t)$.

  #hyp_box(title: "Key caveats")[
    - Fit $hat(m)$ on *untreated* observations only ($D_(i t) = 0$: never- and not-yet-treated), otherwise it absorbs part of the effect.
    - Flexible ML: *cross-fit* (predict each unit with a model not trained on it) to avoid overfitting.
    - *Overlap*: untreated observations needed at every $(X_i, t)$ where treated units are (#link(<annex-overlap>)[annex]).
  ]
]

#slide(title: "Simulation: staggered treatment with pretrends")[
  #set text(size: 16pt)
  #grid(
    columns: (1fr, 1fr),
    gutter: 1em,
    [
      === Data generating process

      #eq(size: 0.9em)[
        $Y_(i t) = alpha_i + beta t + gamma (X_(1 i)^2 + X_(1 i) X_(2 i)) dot t + tau_(k) dot D_(i t) + epsilon_(i t)$
      ]

      - $alpha_i$: unit fixed effect
      - $beta t$: common time trend
      - $gamma (X_(1 i)^2 + X_(1 i) X_(2 i)) dot t$: *non-linear* pretrend driven by covariates $X_i = (X_(1 i), X_(2 i))$
      - $tau_(k)$: dynamic effect at event time $k = t - t_i^("adopt")$ ($= 2 dot 0.5^k$ for $k >= 0$)
      - $D_(i t)$: treatment indicator
    ],
    [
      #figure(
        image("img/pyfigures/did_true_effect_path.png", width: 80%),
        caption: [True dynamic effect: starts at 2.0, half-life = 1 period.],
      )
    ],
  )

  #pause

  === Staggered adoption
  - Cohorts adopt at $t = 3, 5, 7$, or never
  - $X_(1 i) tilde cal(N)(0.5, 0.4^2)$; higher $X_(1 i)$ $arrow.r$ earlier adoption $arrow.r$ confounding *with overlap*
]

#slide(title: "Simulated data: staggered adoption")[
  #figure(
    image("img/pyfigures/did_staggered_pretrends.png", width: 80%),
    caption: [Individual units colored by adoption cohort, with cohort means.],
  )
]

#slide(title: "Aligned at treatment: clear pretrend violation")[
  #grid(
    columns: (1fr, 2fr),
    gutter: 1.5em,
    align: (left + horizon, center + horizon),
    [
      #set text(size: 18pt)
      When aligned at treatment time (event time = 0),\
      *Clear common pretrend violation*: treated cohorts diverge from controls _before_ treatment.

      -> Need for conditional parallel trends
    ],
    [
      #figure(
        image("img/pyfigures/did_staggered_pretrends_aligned.png", width: 100%),
        caption: [Cohort means aligned at treatment.],
      )
    ],
  )
]

#slide(title: "Naive TWFE event-study estimation : theory says it should fail")[
  #set text(size: 18pt)
  #grid(
    columns: (1fr, 1fr),
    gutter: 1.5em,
    align: (left + horizon, center + horizon),
    [
      === TWFE with event-time interactions

      #eq(size: 0.85em)[
        $Y_(i t) = alpha_i + lambda_t + sum_(k != -1) tau_(k) dot D_(i t) dot bb(1)(t - t_i^("adopt") = k) + epsilon_(i t)$
      ]

      - Unit fixed effects $alpha_i$ + time fixed effects $lambda_t$
      - Interaction of treatment with time-to-treatment dummies

      #v(0.5em)
      Pretrends not so visible in placebo coeffs ($ell < 0$)\
      But *biased effects* after treatment.
    ],
    [
      #figure(
        image("img/pyfigures/did_event_study_twfe_style.png", width: 100%),
        caption: [TWFE event-study estimates.],
      )
    ],
  )
]

#slide(title: "Event-study estimates: raw (pretrends visible)")[
  #set text(size: 18pt)
  #grid(
    columns: (1fr, 1fr),
    gutter: 1.5em,
    align: (left + horizon, center + horizon),
    [
      === Estimator: de Chaisemartin & d'Haultfoeuille

      #eq[
        $hat(tau)_ell$ = DiD $ell$ periods after the switch
      ]

      Compares switchers to their controls at each $ell$:
      - *Switcher*: unit whose treatment status changes between $t-1$ and $t$.
      - *Control ("stayer")*: unit whose treatment status is unchanged between $t-1$ and $t$. It remains in the switcher's original state $d$.

      #v(0.5em)
      Placebos show *non-zero pretrends*.\
      *Biased effects* after treatment.
    ],
    [
      #figure(
        image("img/pyfigures/did_event_study_wo_controls.png", width: 100%),
        caption: [Event-study estimates.],
      )
    ],
  )
]

#slide(title: "Residualization: linear vs gradient boosting")[
  #set text(size: 16pt)
  #grid(
    columns: (1fr, 1fr),
    gutter: 1em,
    [
      === Linear model
      Additive OLS on $X_(1 i)$, $X_(2 i)$, $t$: covariate terms absorbed by unit FE, $t$ by time FE $arrow.r$ *same estimates as raw DiD*.

      #figure(
        image("img/pyfigures/did_resid_linear.png", width: 90%),
      )
    ],
    [
      === Gradient boosting (cross-fitted)
      Same features, fit on untreated observations: learns the non-linear trend $gamma (X_(1 i)^2 + X_(1 i) X_(2 i)) t$ without specifying it.

      #figure(
        image("img/pyfigures/did_resid_boosting.png", width: 90%),
      )
      #text(size: 15pt)[⚠️ #link(<annex-overlap>)[Failure without overlap in annex $arrow.r$]]
    ],
  )
]

#slide(title: "Why residualisation works?")[
  #set text(size: 18pt)

  - *FWL (Frisch–Waugh–Lovell)*: the coefficient on $D$ in a joint regression of $Y$ on $D$ and $X$ equals the coefficient from regressing the residuals of $Y ~ X$ on the residuals of $D ~ X$. Residualising is not ad hoc.

  - We can residualise with *a model of the treatment* $D ~ X$ *and* *a model of the outcome* $Y ~ X$: this is the *double machine learning* approach.

  - Next sessions will detail the theory behind it in the general case.

  - For event studies, the maths are in @callaway2021difference.
]

#slide(title: "Resources for Difference-in-Differences")[
  #set text(size: 18pt)
  #grid(
    columns: (0.95fr, 1.15fr),
    gutter: 1.2em,
    align: (left + horizon, center + horizon),
    [
      == Which DiD estimator should I use?
      #link(
        "https://credible-answers.github.io/Which-Difference-in-Differences-estimator-should-I-use/",
      )[credible-answers.github.io]

      #v(0.5em)
      == Packages
      - *Naive & efficient TWFE*: #link("https://pyfixest.org/")[`pyfixest`]
      - *More elaborated designs*: #link("https://credible-answers.github.io/packages.html")[credible-answers.github.io/packages]
      - *Non-linear conditional trends (preferred)*: #link("https://docs.doubleml.org/stable/guide/models.html#difference-in-differences-models-did")[`doubleml`] @bach2022doubleml: doubly-robust DiD @santanna2020doubly with cross-fitted ML (#link(<annex-doubleml>)[annex])

      #v(0.5em)
      == Book
      @de2026causal
    ],
    [
      #figure(
        image("img/practical_ml_usage/which_did_estimator.png", width: 100%),
        caption: [credible-answers.github.io.],
      )
    ],
  )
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

#set align(top)
#set text(size: 22pt, style: "normal")
#show: appendix

#heading(depth: 1, outlined: false)[Annex: Interpretability]

#slide(title: "Definition of interpretability")[
  #metadata("annex-interpretability") <annex-interpretability>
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

#heading(depth: 1, outlined: false)[Annex: Failure of overlap in residualization]

#slide(title: "No-overlap simulation: data generating process")[
  #metadata("annex-overlap") <annex-overlap>
  #set text(size: 18pt)
  Same outcome model as in the main simulation:
  #eq[
    $Y_(i t) = alpha_i + beta t + gamma (X_(1 i)^2 + X_(1 i) X_(2 i)) dot t + tau_(k) dot D_(i t) + epsilon_(i t)$
  ]

  Only the link between the covariate $X_(1 i)$ and the adoption cohort $g = t_i^("adopt")$ changes:
  #grid(
    columns: (1fr, 1fr),
    gutter: 1.5em,
    [
      === Main simulation (overlap)
      - $X_(1 i) tilde cal(N)(0.5, 0.4^2)$ for all units
      - $P(g | X_(1 i))$: multinomial logit, early adoption more likely when $X_(1 i)$ is high
      - Every cohort spans the whole range of $X_1$
    ],
    [
      === Annex simulation (no overlap)
      - $X_(1 i) tilde cal(N)(mu_g, 0.3^2)$, cohort-specific mean
      - $mu_g = 1, 0.75, 0.5, 0.25$ for $g = 3, 5, 7$, never
      - High-$X_1$ units are all early adopters
    ],
  )

  #hyp_box(title: "Consequence")[
    No untreated observation at (high $X_1$, late $t$): exactly where $hat(m)$ must predict the untreated outcome of the treated units.
  ]
]

#slide(title: "Gradient boosting fails without overlap")[
  #grid(
    columns: (1fr, 1.3fr),
    gutter: 1.5em,
    align: (left + horizon, center + horizon),
    [
      #set text(size: 18pt)
      Same cross-fitted gradient boosting as in the main simulation.

      #v(0.5em)
      - Trees cannot extrapolate: the prediction at (high $X_1$, late $t$) averages training rows with *smaller $X_1$ or earlier $t$*
      - $arrow.r$ underestimates the trend: the pretrend leaks into the post-treatment residuals
      - $arrow.r$ bias *grows with time since treatment*
    ],
    [
      #figure(
        image("img/pyfigures/did_resid_boosting_no_overlap.png", width: 100%),
        caption: [DiD on boosting residuals, no-overlap simulation.],
      )
    ],
  )
]

#slide(title: [Diagnostic: is there overlap in $(X_1, t)$?])[
  #set text(size: 18pt)
  Plot the training data of $hat(m)$ (untreated observations) against the points where it must predict (treated observations).
  #figure(
    image("img/pyfigures/did_overlap_diagnostic.png", width: 95%),
    caption: [Treated points outside the cloud of untreated points require extrapolation.],
  )
]

#heading(depth: 1, outlined: false)[Annex: Doubly-robust DiD with `doubleml`]

#slide(title: [Same simulation with `doubleml`: doubly-robust DiD])[
  #metadata("annex-doubleml") <annex-doubleml>
  #grid(
    columns: (1fr, 1.2fr),
    gutter: 1.5em,
    align: (left + horizon, center + horizon),
    [
      #set text(size: 16pt)
      `DoubleMLDIDMulti` @bach2022doubleml: one ATT$(g, t)$ per cohort and period @callaway2021difference, aggregated in an event study.

      #v(0.3em)
      Doubly-robust score @santanna2020doubly, two cross-fitted learners:
      - $g(X_i) = EE[Y_t - Y_("pre") | X_i, "control"]$: conditional trend *in first differences*
      - $m(X_i)$: propensity score

      #v(0.3em)
      Here both are gradient boosting, controls = not-yet-treated.

      #v(0.3em)
      ✓ No pretrend; true effect inside every CI (but noisier than residualization)\
      ✓ Valid inference accounting for nuisance estimation\
      ✗ Still requires *overlap*\
      ✗ Slower: 2 learners $times$ folds $times$ each $(g, t)$
    ],
    [
      #figure(
        image("img/pyfigures/did_doubleml_boosting.png", width: 100%),
        caption: [Event time $e = 0$: first treated period ($e = ell - 1$).],
      )
    ],
  )
]
