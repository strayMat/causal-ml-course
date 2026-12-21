// Use touying for slides
// documentation link : https://typst.app/universe/package/touying

#import "@preview/touying:0.6.1": *
#import "@preview/embiggen:0.0.1": * // LaTeX-like delimiter sizing for Typst
#import "@preview/codly:1.3.0": * // Code highlighting for Typst
#show: codly-init
#import "@preview/codly-languages:0.1.10": * // Code highlighting for Typst
#codly(languages: codly-languages)
#import "@preview/showybox:2.0.4": showybox

// For DAGs (uncomment if needed, as in po_reminder_and_dags.typ)
// #import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node
// #let fletcher-diagram = touying-reducer.with(reduce: fletcher.diagram, cover: fletcher.hide)

#import themes.metropolis: *

#show: metropolis-theme//.with(footer: [ENSAE, Introduction course])

// Make the paper dimensions fit for a presentation and the text larger
//#set page(paper: "4:3")
#set text(size: 22pt)
#set par(justify: true)
#set figure(numbering: none)
//#show math.equation: set text(font: "Fira Math")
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
  set text(fill: rgb("#d39e57"))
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

#let imp_block(title: "", body) = {
  my_box(title, rgb("#d35757"), body)
}

#let ex_block(title: "", body) = {
  my_box(title, rgb("#57d39e"), body)
}

#show link: set text(fill: rgb("#3788d3"))

#let bibliography = bibliography("biblio.bib", style: "apa")

#title-slide(
  author: [Matthieu Doutreligne],
  title: "Explainable Machine Learning",
  subtitle: [Machine Learning for econometrics #linebreak()],
  // date: "…",
  extra: [Inspired by the excellent course from #link("https://giannifranchi.github.io/Explainable-AI-Course/", "Gianni Franchi") (MVA)],
)

#slide(title: "Table of contents")[
  #outline(depth: 1)
]

#slide(title: "Where causal inference, Double ML and ML are useful")[
  - *CI*: general toolbox useful in many data-heavy applied fields, combination
  - *DML*: residual confounding in convincing designs (removing pretrends in DiD)
    and HTE study (eg. find subgroups in RCTs where propensity scores are known)
  - *ML*: useful for extrapolation of survey, text-mining
    (eg. Thibault study on oil)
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
    $ phi_i = sum_(S subset.eq F \\ {i}) frac(|S|! (|F| - |S| - 1)!, |F|!)
      [v(union(S, {i})) - v(S)] $
  - Fairness axioms: efficiency, symmetry, null player, linearity.
  - Computation: exact $O(2^d)$; *Kernel SHAP*: weighted least squares on
    sampled subsets; *permutation-based SHAP*.
]

#set align(left)
#set text(size: 20pt, style: "italic")
#slide(title: "Bibliography")[
  #bibliography
]

// ============================================================
// Deck structure: add sections with `=` headings and content
// slides with `#slide(title: [...])[...]`. Example:
//
// = Why explainability?
//
// #slide(title: "My first slide")[
//   - a bullet point
//   - $hat(y) = X beta$
// ]
//
// Code highlighting (codly):
//
// ```python
// import shap
// ```
//
// And the bibliography slide at the end:
//
// #set align(left)
// #set text(size: 20pt, style: "italic")
// #slide(title: "Bibliography")[
//   #bibliography
// ]
// ============================================================
