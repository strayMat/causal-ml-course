// Use touying for slides
// documentation link : https://typst.app/universe/package/touying

#import "@preview/touying:0.6.1": *
#import "@preview/embiggen:0.0.1": * // LaTeX-like delimiter sizing for Typst
#import "@preview/codly:1.3.0": * // Code highlighting for Typst
#show: codly-init
#import "@preview/codly-languages:0.1.10": * // Code highlighting for Typst
#codly(languages: codly-languages)
#import "@preview/showybox:2.0.4": showybox
#import "@preview/fletcher:0.5.8" as fletcher: diagram, edge, node // for the agent diagram
#import "@preview/cetz:0.3.4" // for the gradient descent schema

#import themes.metropolis: *

#show: metropolis-theme.with(
  // sections (=), subsections (==), then slides
  config-common(slide-level: 3, new-subsection-slide-fn: new-section-slide.with(level: 2)),
)//.with(footer: [ENSAE, Introduction course])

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


#let argmin(body) = {
  $#math.op("argmin", limits: true) _(body)$
}

#let c_treated(body) = {
  set text(fill: blue)
  body
}

#let eq(body, size: 1.4em) = {
  set align(center)
  set text(size: size)
  body
}

// Slides are provided by touying/metropolis; no custom slide macro needed


#let my_box(title, color, body) = {
  showybox(
    title-style: (
      color: black,
      weight: "regular",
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
    align(center, body),
  )
}

#let hyp_box(title: "Assumption", body) = {
  my_box(title, rgb("#d39e57"), body)
}


#let def_box(title: "Definition", body) = {
  my_box(title, rgb("#57b4d3"), body)
}

#show link: set text(fill: rgb("#3788d3"))


#title-slide(
  author: [Matthieu Doutreligne],
  title: "Machine Learning for econometrics",
  subtitle: "Flexible models for tabular data",
  date: "February 3rd, 2026",
  extra: [A lot of today's content is taken from the excellent #link("https://inria.github.io/scikit-learn-mooc/toc.html", "sklearn mooc") @loic_esteve_2022_7220307],
)

#slide(title: "Reminder from previous session")[

  - Statistical learning 101: bias-variance trade-off

  - Regularization for linear models: Lasso, Ridge, Post Lasso

  - Transformation of variables: polynomial regression

  #uncover(2)[🤔 But... How to select the best model? the best hyper-parameters?\
    eg. regularization strength for Ridge]
]


#slide(title: "Table of contents")[
  #outline(depth: 1)
]

//#new-section-slide("Model evaluation and selection with cross-validation")
= Model evaluation and selection with cross-validation

#slide(title: "A closer look at model evaluation: Wage example")[
  == Example with the Wage dataset

  - Raw dataset: (N=534, p=11)

  #only(1)[
    #figure(image("img/flexible_models/wage_head.png"))
  ]

  #uncover((2, 3))[
    - Transformation: encoding categorical data, scaling numerical data: (N=534, p=23)
  ]

  #only(2)[
    #figure(image("img/flexible_models/wage_transformed_head.png"))
  ]

  #uncover(3)[
    - Regressor: Lasso with regularization parameter ($alpha=10$)
  ]
  #only(3)[
    #figure(
      image(
        "img/flexible_models/wage_pipeline.png",
        width: 50%,
      ),
    )
  ]
]

#slide(title: "Repeated train/test splits")[
  #only(1)[
    == Splitting once: In red, the training set, in blue, the test set

    #figure(
      image(
        "img/pyfigures/train_test_split_visualization_seed_0.png",
        width: 65%,
      ),
    )
  ]
  #only(2)[
    == But we could have chosen another split ! Yielding a different MAE

    #figure(
      image(
        "img/pyfigures/train_test_split_visualization_seed_1.png",
        width: 65%,
      ),
    )
  ]

  #only(3)[
    == And another split...

    #figure(
      image(
        "img/pyfigures/train_test_split_visualization_seed_3.png",
        width: 65%,
      ),
    )
  ]

  #only(4)[
    == Splitting ten times

    #figure(
      image(
        "img/pyfigures/train_test_split_visualization_seed_9.png",
        width: 65%,
      ),
    )
    == 🎉 Distribution of MAE: $3.71 plus.minus 0.26$
  ]
]

#slide(title: "Repeated exclusive train/test splits = Cross-validation")[

  Practical usage with sklearn: `cross_validate`.

  #only((1, 2))[
    ```python
    from sklearn.model_selection import cross_validate
    cv_results = cross_validate(
        pipeline, X, y, cv=5, scoring="neg_mean_absolute_error"
    )
    ```
  ]
  #only(2)[
    - 🙂 Robustly estimate generalization performance.
    - 🤩 Estimate data variability of the performance : bigger source of variation in ML @bouthillier2021accounting.
    - 🚀 Let's use it to select the best models among several candidates!
  ]
]

// #slide(title: "Repeated non-exclusive train/test splits = Bootstrapping")[


//   #only(1)[
//     === Practical usage with sklearn: `cross_validate` and `ShuffleSplit`.
//     ```python
//     from sklearn.model_selection import cross_validate
//     from sklearn.model_selection import ShuffleSplit

//     cv = ShuffleSplit(n_splits=40, test_size=0.3, random_state=0)
//     cv_results = cross_validate(
//         regressor, data, target, cv=cv, scoring="neg_mean_absolute_error"
//     )
//     ```
//   ]
//   #only(2)[
//     === Why?
//     - ⚠️ Cross-validation underestimates the variability of the performance @bates2024cross
//    - 🚀 Nested cross-validation helps increasing nominal coverage of the confidence intervals.
//   ]
// ]

#slide(title: [Cross-validation for model selection: choose best $alpha$ for lasso])[
  === Wage pipeline

  #only(1)[
    #figure(
      image(
        "img/flexible_models/wage_pipeline.png",
        width: 70%,
      ),
    )
    What is the best $alpha$ value for the Lasso regularization?
  ]

  #only((2, 3))[
    === Random search over a distribution of $alpha$ values
  ]

  #only(2)[
    #set text(size: 20pt)
    ```python
    param_distributions = {"lasso__alpha": loguniform(1e-6, 1e3)}
    model_random_search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_distributions,
        n_iter=10, # number of hyper-parameters sampled
        cv=5, # number of folds for the cross-validation
        scoring="neg_mean_absolute_error", # score to optimize
    )
    model_random_search.fit(X, y)
    ```
  ]

  #only(3)[
    === Goal: Identify the best $alpha$ value(s)
    #figure(
      image(
        "img/pyfigures/lasso_random_search_cv.svg",
        width: 50%,
      ),
    )
  ]
]

#slide(title: [Random search more efficient than grid search @bergstra12])[

  #grid(columns: (1fr, 1fr), gutter: 3mm)[
    #figure(
      image(
        "img/flexible_models/grid_vs_random_search.svg",
        width: 100%,
      ),
    )][
    - Grid search: Explores HP along all fixed directions (waste of time if one parameter is not important)
    - Grid search: good HP may fall between grid points
    - Random search: explores hyper-parameters in every direction
  ]
]


#slide(title: "What final model to use for new prediction?")[
  - Often used in practice: *refit on the full data* the model with the best hyper-parameters.

  #uncover((2, 3))[
    - Theoretically motivated: Aggregate outputs from the cross-validate estimators of the best model:
    #eq[$hat(y) = 1/K sum_(k=1)^K hat(y)_k$] #h(2em)where $hat(y)_k$ is the prediction of the model trained on the $k$-th fold.
  ]

  #uncover(3)[
    - #text(fill: orange)[Averaging the estimators of the best model] selected by cross-validation select the best model for generalization performances @van2007super.
  ]
]

#slide(title: [Naive cross-validation to select and estimate the best performances])[
  == Hyper-parameters selection is a kind of model fitting

  Using a single loop of cross-validation, the *full dataset* is used to:
  - *Select* the best hyper-parameters
  - *Estimate* the generalization performance of the selected model

  #uncover((2, 3))[
    == ⚠️ Naive cross-validation can lead to overfitting and over-optimistic performance estimation
  ]
  #uncover(3)[
    == 🚀 Solution: Nested cross-validation @varoquaux2017assessing
  ]
]

#slide(title: [Nested cross-validation to select and estimate the best performances])[
  - Inner CV loop to select the best hyper-parameters
  - Outer loop to estimate the generalization performance of the selected model
  #figure(image("img/flexible_models/nested_cross_validation.png", width: 70%))
]


#slide(title: "Over-optimistic performance estimation: Toy example")[
  #grid(columns: (1fr, 1fr), gutter: 3mm)[
    - Dataset: Breast cancer (N, p) = (569, 30)
    - Classifier: RandomForestClassifier with multiple choices of hyper-parameter
  ][
    #figure(
      image(
        "img/pyfigures/3_flexible_models_cross_validation_nested_overfitting.svg",
        width: 100%,
      ),
    )
  ]
]

#slide(title: "Nested cross-validation : An overview of the full procedure")[
  #figure(image("img/flexible_models/grid_search_workflow.png", width: 70%))
]
// #slide(title: [Over-optimistic performance estimation: Real life example #emoji.skull])[
//   //https://www.nature.com/articles/s41746-022-00592-y
//   // intersting but a bit hard to explain in few words
// ]


= Flexible models: Tree, random forests and boosting

#slide(title: "What is a decision tree? An example.")[
  #figure(image("img/flexible_models/tree_example.svg", width: 80%))
]

#slide(title: "Growing a classification tree")[
  #grid(columns: (1fr, 1fr), gutter: 3mm)[
    #only(1)[
      #figure(image("img/flexible_models/tree_blue_orange1.svg", width: 90%))
    ]
    #only(2)[
      #figure(image("img/flexible_models/tree_blue_orange2.svg", width: 90%))
    ]
    #only(3)[
      #figure(image("img/flexible_models/tree_blue_orange3.svg", width: 90%))
    ]
  ][
    #only(1)[
      #figure(image("img/flexible_models/tree2D_1split.svg", width: 90%))
    ]
    #only(2)[
      #figure(image("img/flexible_models/tree2D_2split.svg", width: 90%))
    ]
    #only(3)[
      #figure(image("img/flexible_models/tree2D_3split.svg", width: 90%))
    ]
  ]
]


#slide(title: "Growing a regression tree")[
  #grid(columns: (1fr, 1fr), gutter: 3mm)[
    #only(1)[
      #figure(image("img/flexible_models/tree_regression_structure1.svg", width: 90%))
    ]
    #only(2)[
      #figure(image("img/flexible_models/tree_regression_structure2.svg", width: 90%))
    ]
    #only((3, 4))[
      #figure(image("img/flexible_models/tree_regression_structure3.svg", width: 90%))
    ]
  ][
    #only(1)[
      #figure(image("img/flexible_models/tree_regression2.svg", width: 90%))
    ]
    #only(2)[
      #figure(image("img/flexible_models/tree_regression3.svg", width: 90%))
    ]
    #only((3, 4))[
      #figure(image("img/flexible_models/tree_regression4.svg", width: 90%))
    ]
    #only(4)[
      Remark: Trees don't extrapolate\ outside training data
    ]
  ]
]


#slide(title: "How the best split is chosen?")[
  === The best split minimizes an impurity criteria
  - For the next left and right nodes
  - Over all features
  - And all possible splits

  #pause
  === Formally

  Let the data at node $m$ be $Q_m$ with $n_m$ samples. For a candidate split on feature $j$ and threshold $t_m$ $theta=(j, t_m)$, the split yields: \

  #align(center)[$Q_m^("left")(theta)={(x,y)|x_j<=t_m}$ and $Q_m^("right")(theta)=Q_m backslash Q_m^("left")(theta)$]

  #pause

  Then $theta^(*)$ is chosen to minimize the impurity criteria averaged over the two children nodes:

  $theta^(*) = "argmin"_(j, t_m) [n_m^"left" / n_m H(Q_m^("left")(theta)) + n_m^"right" / n_m H(Q_m^("right")(theta))]$ with $H$ the impurity criteria.
]

#slide(title: "Impurity criteria")[

  == Classification
  === Gini impurity
  #align(center)[
    $H(Q_m) = sum_k p_(m k) (1 - p_(m k))$ with $p_(m k) = 1 / n_m sum_(y in Q_m) I(y = k)$]
  #pause

  === Cross-entropy
  #align(center)[
    $H(Q_m) = - sum_(k in K) p_(m k) log(p_(m k))$
  ]
  #pause

  == Regression
  === Mean squared error

  #align(center)[$H(Q_m) = 1 / n_m sum_(y in Q_m) (y - dash(y_m))^2$ where $dash(y_m) = 1 / n_m sum_(y in Q_m) y$
  ]
]

#slide(title: "Chose the best split: example")[
  #only(1)[
    #grid(columns: (1fr, 2fr), gutter: 3mm)[
      == Random split
    ][
      #figure(image("img/pyfigures/tree_random_split.svg", width: 110%))
    ]
  ]
  #only(2)[
    #grid(columns: (1fr, 2fr), gutter: 3mm)[
      == Moving the split to the right from one point
    ][
      #figure(image("img/pyfigures/tree_split_2.svg", width: 110%))
    ]

  ]
  #only(3)[
    #grid(columns: (1fr, 2fr), gutter: 3mm)[
      == Moving the split to the right from 10 points
    ][
      #figure(image("img/pyfigures/tree_split_10.svg", width: 110%))
    ]
  ]
  #only(4)[
    #grid(columns: (1fr, 2fr), gutter: 3mm)[
      == Moving the split to the right from 20 points
    ][
      #figure(image("img/pyfigures/tree_split_19.svg", width: 110%))
    ]
  ]
  #only(5)[
    #grid(columns: (1fr, 2fr), gutter: 3mm)[
      == Best split
    ][
      #figure(image("img/pyfigures/tree_best_split.svg", width: 110%))
    ]
  ]
]

#slide(title: "Tree depth and overfitting")[
  #set align(center + top)
  #grid(
    columns: (auto, auto, auto),
    gutter: 1pt,
    [

      #image("img/flexible_models/dt_underfit.svg", width: 90%)
      Underfitting\
      `max_depth` or\
      `max_leaf_nodes` \
      too small],
    [
      #uncover(3)[
        #image("img/flexible_models/dt_fit.svg", width: 90%)
        Best trade-off]
    ],
    [
      #uncover((2, 3))[
        #image("img/flexible_models/dt_overfit.svg", width: 90%)
        Overfitting\
        `max_depth` or\
        `max_leaf_nodes`\
        too large
      ]],
  )
]

#slide(title: "Main hyper-parameters of tree models")[
  #set text(size: 20pt)
  ```python
  DecisionTreeRegressor(
      criterion="squared error",
      max_depth=None, # Tree depth (assume symetric trees)
      min_samples_split=2, # Tree depth (allowing asymetric trees)
      min_samples_leaf=1, # Tree depth (allowing asymetric trees)
      max_leaf_nodes=None, # Tree depth (allowing asymetric trees)
      min_impurity_decrease=0.0, # Tree depth (allowing asymetric trees)
  )
  ```
]

#slide(title: "Pros and cons of trees")[

  == Pros

  - Easy to interpret
  - Handle mixed types of data: numerical, categorical and missing data
  - Handle interactions
  - Fast to fit

  #pause
  == Cons

  - Prone to overfitting
  - Unstable: small changes in the data can lead to very different trees
  - Mostly useful as a building block for ensemble models: random forests and boosting trees
]


#slide(title: "Ensemble models: Bagging ie. Bootstrap AGGregatING")[


  === Bootstrap resampling (random sampling with replacement) proposed by @breiman1996bagging

  === Built upon Bootstrap, introduced by @efron1992bootstrap to estimate the variance of an estimator.

  #pause
  === Bagging is used in machine learning to reduce the variance of a model prone to overfitting

  === Can be used with any model!
]

#slide(title: "Random forests: Bagging with classification trees
")[
  #set align(top)
  #grid(columns: (1fr, 1fr), gutter: 3mm)[
    === Full dataset
    #only((1, 2))[
      #figure(image("img/flexible_models/bagging0.svg", width: 80%))
    ]
    #only(3)[
      #figure(image("img/flexible_models/bagging0_cross.svg", width: 80%))
      For a new observation, each tree predicts a class
    ]
  ][
    === Three bootstrap samples
    #only(1)[
      #figure(image("img/flexible_models/bagging.svg", width: 90%))
    ]
    #only(2)[
      #figure(image("img/flexible_models/bagging_line.svg", width: 90%))
      #figure(image("img/flexible_models/bagging_trees.svg", width: 90%))
    ]
    #only(3)[
      #figure(image("img/flexible_models/bagging_cross.svg", width: 83%))
      #figure(image("img/flexible_models/bagging_trees_predict.svg", width: 83%))
      #figure(image("img/flexible_models/bagging_vote.svg", width: 83%))
    ]
  ]
]
#slide(title: "Random forests: Bagging with regression trees")[
  #only(1)[
    #figure(image("img/flexible_models/bagging_reg_data.svg", width: 50%))
  ]
]
#slide(title: "Random forests: Bagging with regression trees")[
  #set align(top)
  #only(1)[
    #figure(image("img/flexible_models/bagging_reg_grey.svg", width: 100%))
  ]
  #only((2, 3))[
    #figure(image("img/flexible_models/bagging_reg_grey_fitted.svg", width: 100%))
  ]
  #h(1em)
  #grid(columns: (1fr, 1fr), gutter: 3mm)[
    #uncover((1, 2, 3))[
      === Bootstrap multiple subsets
    ]
    #uncover((2, 3))[
      === Fit one model to each subset
    ]
    #uncover(3)[
      === Average the predictions
    ]
  ][
    #only(3)[
      #figure(image("img/flexible_models/bagging_reg_blue.svg", width: 60%))
    ]
  ]
]

#slide(title: "Main hyper-parameters of random forests")[
  #set text(size: 18pt)
  ```python
  sklearn.ensemble.RandomForestRegressor(
    n_estimators=100, # Number of trees to fit (sample randomization): not useful to tune in practice
    criterion='squared_error',
    max_depth=None, # tree regularization
    min_samples_split=2, # tree regularization
    min_samples_leaf=1, # tree regularization
    min_impurity_decrease=0.0, # tree regularization
    n_jobs=None, # Number of jobs to run in parallel
    random_state=None, # Seed for randomization
    max_features=1.0, # Number/ratio of features at each split (feature randomization)
    max_samples = None # Number of sample to draw (with replacement) for each tree
   )
  ```
]
//#slide(title: "Therorical advantages of random forests to reduce overfitting")[ ]

#slide(title: "Random Forests are bagged randomized decision trees")[
  == Random forests
  - For each tree a random subset of samples are selected
  - At each split a random subset of features are selected (more randomization)
  - The best split is taken among the restricted subset
  - Feature randomization decorrelates the prediction errors
  - Uncorrelated errors make bagging work better

  #pause
  == Take away

  - Bagging and random forests fit trees independently
  - Each deep tree overfits individually
  - Averaging the tree predictions reduces overfitting
]

#slide(title: "Boosting: Adaptive boosting")[
  == Boosting use multiple iterative models

  - Use of simple underfitting models: eg. shallow trees

  - Each model corrects the errors of the previous one

  #pause
  == Two examples of boosting

  - Adaptive boosting (AdaBoost): reweight mispredicted samples at each step @friedman2000additive

  - Gradient boosting: predict the negative errors of previous models at each step @friedman2001greedy
]

#slide(title: "Boosting: Adaptive boosting, classification example")[
  #grid(columns: (1fr, 1fr), gutter: 3mm)[
    #only(1)[
      #figure(image("img/flexible_models/boosting0.svg"))
    ]
    #only(2)[
      == First prediction:
      #figure(image("img/flexible_models/boosting1.svg"))
    ]
    #only(3)[
      #figure(image("img/flexible_models/boosting2.svg"))
    ]
    #only(4)[
      #figure(image("img/flexible_models/boosting3.svg"))
    ]
  ][
    #only(2)[
      #figure(image("img/flexible_models/boosting_trees1.svg"))
    ]
    #only(3)[
      #figure(image("img/flexible_models/boosting_trees2.svg"))
    ]
    #only(4)[
      #figure(image("img/flexible_models/boosting_trees3.svg"))
      == At each step, reweights \
      == mispredicted samples
    ]
  ]
]


#slide(title: "Adaboost for classification: choice of the weight")[

  === 🔎 Motivation in @murphy2022probabilistic

  + Initialize the observation weights $w_i = 1/N, i = 1..N$
  #uncover((2, 3, 4, 5, 6, 7, 8))[

    + For m = 1 to M (iterate):
  ]
  #uncover((3, 4, 5, 6, 7, 8))[

    🔸Fit a classifier $F_m (x)$ to the training data using weights $w_i$\
  ]
  #uncover((4, 5, 6, 7, 8))[

    🔸 Compute $"err"_m = (sum_(i=1)^N w_i bb(1)[y_i != F_m (x_i)]) / (sum_(i=1) w_i)$\
  ]
  #uncover((5, 6, 7, 8))[

    🔸 Compute $alpha_m = 1/2 log((1 - "err"_m )/"err"_m)$ ranging from $0$, big overall error to $+infinity$, no error\
  ]
  #uncover((6, 7, 8))[

    🔸 Set $w_i arrow w_i exp[2 alpha_m bb(1)[y_i !=F_m (x_i )] e^(-alpha_m)$ for $i = 1..N$\
  ]
  #uncover((7, 8))[
    3. Output $F(x) = "sign"(sum_(i=1)^M alpha_m F_m(x))$\
  ]
]

#slide(title: "Adaboost: Take-away")[

  - Sequentially fit weak learners (eg. shallow trees)
  - Each new learner corrects the errors of the previous one thanks to sample weights
  - The final model is a weighted sum of the weak learners
  - The weights are learned by the algorithm to given more importance to errors
  - Any weak learner can be used

  #only(2)[
    == Adaboost is tailored to a specific loss function (exponential loss)

    🤔 Can we exploit the boosting idea for any loss function?
  ]
]

#slide(title: "Gradient boosting: how to choose the iterative learners?")[
  === Boosting formulation

  $F_m(x) = F_(m-1)(x)+h_m(x)$ with $F_(m-1)$ the previous estimator, $h_m$, new week learner.

  === Minimization problem

  $h_m = argmin(h) (L_m)=argmin(h) sum_(i=1)^n l(y_i, F_(m-1)(x_i)+h(x_i))$

  Expand the loss inside the sum using #text(fill: orange)[a Taylor expansion.]\

  #uncover((3, 4))[
    $l(y_i, F_(m-1)(x_i) + h(x_i)) = underbrace(l(y_i, F_(m-1)(x_i)), "constant in "h(x_i)) + h(x_i) underbrace((partial l (y_i, F(x_i))) / (partial F(x_i))]_(F=F_(m-1)), \u{225D} g_i", the gradient")$
  ]

  #only((2, 3))[
    #def_box(title: "🔔Taylor expansion")[
      For $l(dot)$ differentiable: $l(y+h) approx l(y) + h (partial l) / (partial y) (y)$
    ]
  ]

  #only(4)[
    Finally:
    $h_m = argmin(h) sum^n_(i=1) h(x_i) g_i$ -> kind of an inner product $<g, h>$

    So $h_m(x_i)$ should be proportional to $- g_i$, so #text(fill: orange)[fit $h_m$ to the negative gradient.]
  ]
]


#slide(title: "Boosting: Gradient boosting, regression example")[
  #grid(columns: (1fr, 1fr), gutter: 3mm)[
    == Regression
    - squared loss: $l(y, F(x)) = (y - F(x))^2$
    - gradient: $g_i = -2(y_i - F_(m-1)(x_i))$
    💡The new tree should fit the residuals
  ][
    #figure(image("img/pyfigures/gradient_boosting_data.svg", width: 110%))
  ]
]

#slide(title: "Boosting: Gradient boosting, regression example")[

  #grid(columns: (1fr, 2fr), gutter: 3mm)[
    == Fit a shallow tree (depth=3)
  ][
    #figure(image("img/pyfigures/gradient_boosting_fit.svg", width: 85%))
  ]
]
#slide(title: "Boosting: Gradient boosting, regression example")[

  #grid(columns: (1fr, 2fr), gutter: 3mm)[
    == Fit a second tree to the residuals
    - This tree performs poorly on some samples.
  ][
    #figure(image("img/pyfigures/gradient_boosting_residuals.svg", width: 85%))
  ]
]
#slide(title: "Boosting: Gradient boosting, regression example")[
  #grid(columns: (1fr, 2fr), gutter: 3mm)[
    == Fit a second tree to the residuals
    - This tree performs well on some residuals.
    - Zoom on some of these poorly fitted residuals.
  ][
    #figure(image("img/pyfigures/gradient_boosting_residuals_before_zoom.svg", width: 85%))
  ]
]

#slide(title: "Boosting: Gradient boosting, regression example")[

  #grid(columns: (1.1fr, 2fr), gutter: 3mm)[
    #align(top)[
      === Focus on a sample
      $(x_i, y_i) = (-0.454, -0.417)$

      === First tree prediction

      Prediction: $f_1(x_i) = -0.016$

      Residuals: #linebreak() $y_i-f_1(x_i)= -0.401$

      #only(2)[
        === Second tree prediction
        Prediction: $f_2(x_i) = -0.401$

        Residuals: #linebreak() $y_i-f_1(x_i) - f_2(x_i)= 0$

      ]
    ]
  ][
    #only(1)[
      #figure(image("img/pyfigures/gradient_boosting_fit_zoom.svg", width: 85%))
    ]
    #only(2)[
      #figure(image("img/pyfigures/gradient_boosting_residuals_zoom.svg", width: 85%))
    ]
  ]
]


#slide(title: "Faster gradient boosting with binned features")[
  === 😭 Gradient boosting is slow when N>10,000
  Fitting each tree is quite slow: $O(p N log(N))$ operations

  #pause
  === 🚀 XGBoost: eXtreme Gradient Boosting @chen2016xgboost

  - Missing values support
  - Parallelization
  - Second order Taylor expansion

  #pause
  === 🚀 HistGradientBoosting: sklearn implementation of lightGBM @ke2017lightgbm
  - Missing values support
  - Parallelization
  - Discretize numerical features into 256 bins: less costly for tree splitting

]

#slide(title: "Take away for ensemble models")[

  #table(
    columns: 2,
    table.header([#text(fill: orange)[Bagging] (eg. *Random forests*)], [#text(fill: orange)[Boosting]]),

    "Fit trees independently", "Fit trees sequentially",
    "Each deep tree overfits", "Each shallow tree underfits",
    "Averaging the tree predictions reduces overfitting", "Sequentially adding trees reduces underfitting",
  )

]


// Next-token prediction illustration (illustrative probabilities, not from a real model)
#let c-prompt = rgb("#7b3fa0") // purple, shared with the term "Prompt"
#let c-model = rgb("#2f6db5") // blue: the model and its prediction
#let c-harness = rgb("#2e8b57") // green: the harness
#let llm-model(body) = text(fill: c-model, body)
#let llm-harness(body) = text(fill: c-harness, body)

#let next-token(prompt, candidates) = {
  set par(justify: false)
  set text(size: 0.65em)
  block(width: 100%, inset: 0.6em, radius: 4pt, fill: c-prompt.lighten(90%), stroke: c-prompt)[
    *#text(fill: c-prompt)[_Prompt_]* \
    #prompt #box(
      fill: c-model.lighten(80%),
      inset: (x: 0.3em),
      outset: (y: 0.2em),
      radius: 2pt,
    )[*#text(fill: c-model)[?]*]
  ]
  v(0.3em)
  align(center, text(
    fill: gray.darken(30%),
  )[#sym.arrow.b the model computes the probability of each possible continuation])
  v(0.3em)
  grid(
    columns: (auto, 1fr),
    column-gutter: 0.6em,
    row-gutter: 0.45em,
    align: (right + horizon, left + horizon),
    ..candidates
      .enumerate()
      .map(((i, (word, p))) => (
        if i == 0 { [*#text(fill: c-model)[#word]*] } else { word },
        [#box(width: p * 80%, height: 0.8em, fill: if i == 0 { c-model } else { gray.lighten(40%) }) #h(0.3em) #calc.round(p * 100) %],
      ))
      .flatten(),
  )
}


= A primer on deep learning

#slide(title: "Deep learning: a composition of simple layers")[
  #grid(
    columns: (1.4fr, 1fr),
    column-gutter: 1em,
    align: horizon,
    [
      #set par(justify: false)
      #set text(size: 0.85em)
      - Neural network : *composition of $L$ simple learners* (layers):
      #eq(size: 1.1em)[$f_theta (x) = f_L compose dots.c compose f_2 compose f_1 (x)$]
      - Parameters $theta$: ie. weights of all the layers, *learned*.
      #pause
      - Architectures differ by their layers and how they are stacked:
        - convolutions for images
        - *attention* for text: the transformer (right)
      - Each block is repeated $N$ times: depth.
    ],
    [
      #figure(
        image("img/flexible_models/transformer_vaswani2017.png", height: 80%),
        caption: [Transformer architecture @vaswani2017attention],
      )
    ],
  )
]

// Fully connected network drawn with fletcher: 3 inputs, 4 hidden units, 1 output
#let dense-network = {
  let n-in = 3
  let n-hid = 4
  let y-of(i, n) = (i - (n - 1) / 2) * 0.9
  let unit(pos, body, color) = node(pos, body, shape: circle, radius: 0.8em, fill: color.lighten(75%), stroke: color)
  diagram(
    spacing: (3.2em, 1em),
    edge-stroke: 0.6pt + gray,
    ..range(n-in).map(i => unit((0, y-of(i, n-in)), $x_#(i + 1)$, blue)),
    ..range(n-hid).map(j => unit((1, y-of(j, n-hid)), $h_#(j + 1)$, orange)),
    unit((2, 0), $hat(y)$, green),
    ..range(n-in).map(i => range(n-hid).map(j => edge((0, y-of(i, n-in)), (1, y-of(j, n-hid)), "-|>"))).flatten(),
    ..range(n-hid).map(j => edge((1, y-of(j, n-hid)), (2, 0), "-|>")),
  )
}

// Causal self-attention drawn with fletcher: each output z_t mixes the tokens s <= t.
// The edges into the last output are highlighted in orange.
#let attention-layer = {
  let tokens = ("Insee", "publishes", "the", "rate")
  let n = tokens.len()
  diagram(
    spacing: (0.6em, 3.2em),
    edge-stroke: 0.6pt + gray,
    ..range(n).map(s => node(
      (s, 1),
      text(size: 0.7em)[#tokens.at(s) \ $x_#(s + 1)$],
      shape: rect,
      width: 4.6em,
      corner-radius: 4pt,
      fill: blue.lighten(75%),
      stroke: blue,
    )),
    ..range(n).map(t => node(
      (t, 0),
      $z_#(t + 1)$,
      shape: circle,
      radius: 0.8em,
      fill: orange.lighten(75%),
      stroke: orange,
    )),
    ..range(n)
      .map(t => range(t + 1).map(s => if t == n - 1 {
        edge((s, 1), (t, 0), "-|>", stroke: 1.2pt + orange)
      } else {
        edge((s, 1), (t, 0), "-|>")
      }))
      .flatten(),
  )
}

#slide(title: "Two building blocks: dense and attention layers")[
  #set par(justify: false)
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 1.5em,
    row-gutter: 0.6em,
    align: center + horizon,
    [*Fully connected (dense) layer*], [*Causal self-attention layer*],
    box(height: 9em, dense-network), box(height: 9em, attention-layer),
    $ h = sigma(W x + b) $, $ z = "softmax"((Q K^T) / sqrt(d)) V $,
  )
]

// 1D gradient descent: loss curve with a minimum, successive steps going downhill
#let gd-schema = cetz.canvas(length: 1.6cm, {
  import cetz.draw: *
  let loss(t) = 0.5 * calc.pow(t - 2.8, 2) + 0.3
  // axes
  line((0, 0), (5.2, 0), mark: (end: "stealth"), stroke: 0.8pt)
  line((0, 0), (0, 3.9), mark: (end: "stealth"), stroke: 0.8pt)
  content((5.2, -0.3), $theta$)
  content((-0.2, 3.85), $cal(L)(theta)$, anchor: "west")
  // loss curve
  line(..range(4, 53).map(i => (i / 10, loss(i / 10))), stroke: 1.5pt + blue)
  // minimum
  line((2.8, 0), (2.8, loss(2.8)), stroke: (dash: "dashed", paint: gray))
  content((2.8, -0.3), $theta^star$)
  // gradient descent steps
  let steps = (0.6, 1.6, 2.2, 2.5)
  for i in range(steps.len() - 1) {
    line(
      (steps.at(i), loss(steps.at(i))),
      (steps.at(i + 1), loss(steps.at(i + 1))),
      mark: (end: "stealth"),
      stroke: 1.2pt + orange,
    )
  }
  for (i, t) in steps.enumerate() {
    circle((t, loss(t)), radius: 0.07, fill: orange, stroke: none)
  }
  content((steps.at(0), -0.3), $theta_0$)
  line((steps.at(0), 0), (steps.at(0), loss(steps.at(0))), stroke: (dash: "dotted", paint: gray))
  content((1.2, loss(1.1) + 0.2), text(fill: orange)[$- eta nabla cal(L)(theta_0)$], anchor: "south-west")
})

#slide(title: "Training: gradient descent and backpropagation")[
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 1em,
    align: horizon,
    [
      #set par(justify: false)
      #set text(size: 0.85em)
      - Learn $theta$ by minimizing the loss on the data:
      #eq(size: 1.1em)[$cal(L)(theta) = 1/n sum_(i=1)^n ell(f_theta (x_i) - y_i)$]
      - *Gradient descent*: go downhill, step by step
      #eq(size: 1.1em)[$theta arrow.l theta - eta nabla cal(L)(theta)$]
      #pause
      - *Backpropagation* @rumelhart1986learning: computes $nabla cal(L)$ for all the layers with the chain rule, from the output back to the input (#link(<backprop-details>)[details in appendix])
      - In practice: automatic differentiation (PyTorch, JAX)
    ],
    align(center, gd-schema),
  )
]

#slide(title: "What is a Large Language Model (LLM)?")[
  #grid(
    columns: (1.25fr, 1fr),
    column-gutter: 1.2em,
    align: top,
    [
      #set par(justify: false)
      #set text(size: 0.72em)
      - *Task*: *next-token prediction* $p_theta (x_(t+1) | x_1, dots, x_t)$, learned on huge text corpora (no labels needed)
      - *Architecture*: *decoder-only transformer* @vaswani2017attention
        + Tokens #sym.arrow embedding vectors
        + $L$ blocks of [causal self-attention + dense layers]
        + Softmax over the vocabulary
      #pause
      - *Generation*: pick a token, append it, repeat (autoregressive)
      - *Training*: gradient descent + backpropagation, billions of parameters
    ],
    [
      #next-token(
        [Every quarter, Insee publishes the rate of],
        (
          ("unemployment", 0.62),
          ("growth", 0.17),
          ("poverty", 0.08),
          ("births", 0.05),
          ("…", 0.08),
        ),
      )
      #align(center, text(
        size: 0.5em,
        fill: gray,
      )[Illustrative probabilities.])
    ],
  )
  #v(0.3em)
  #text(
    size: 0.6em,
  )[To go further: #link("https://github.com/nathanael-fijalkow/LLM-Course")[Foundations of LLMs, MVA course] @fijalkow2026llm]
]

#slide(title: "Success of deep learning")[

  #grid(columns: (1fr, 1fr), gutter: 3mm)[

    🔸 For images: Convolutional Neural Network (CNN) architecture @russakovsky2015imagenet,\
    🔸 For text: transformer architecture @vaswani2017attention,\
    🔸 For protein folding: transformer architecture @jumper2021highly\

    #uncover(2)[
      🤔 Why not so used in econometrics?
    ]
  ][
    #figure(
      image("img/flexible_models/imagenet.png", width: 90%),
      caption: [Imagenet challenge @russakovsky2015imagenet],
    )

  ]

]


#slide(title: [Answer 1: Limited data settings (typically $N approx 1$ million)])[
  - Typically in economics (but also in industry), we have a limited number of observations

  #figure(
    image("img/flexible_models/2020_kdd_dataset_sizes.png", height: 62%),
    caption: [Typical datasets are mid-sized. This does not change with time (#link("https://www.kdnuggets.com/2020/07/poll-largest-dataset-analyzed-results.html")[KDnuggets poll, 2020]).],
  )
]

#slide(title: "Answer 2: Deep learning underperformed on data tables")[

  === Tailored deep learning architectures lack appropriate prior of tabular data @grinsztajn2022tree

  #figure(image("img/flexible_models/tree_outperforms_dl.png", width: 83%))
]

#slide(title: "But ! Recent work using deep learning for tabular data")[
  #grid(columns: (1fr, 1fr), gutter: 3mm)[
    === Learning appropriate representations (prior) of tabular data

    - TabPFN: large scale pretraining a transformer based model on synthetic tabular data @hollmann2025accurate

    - Allows In-Context Learning (ICL): learn with few examples.

    #uncover(2)[
      - @hollmann2025accurate Figure 4a:\ Comparison on test benchmarks, 29 classification and 28 regression datasets, containing with up to 10,000 samples and 500 features.
    ]
  ][
    #figure(image("img/flexible_models/tabpfn.png", width: 44%))
  ]
]

#slide(title: "Nuance: recent work using deep learning for tabular data")[
  #grid(columns: (1fr, 1fr), gutter: 3mm)[
    == Using Large Language Models (LLM)
    - #text(fill: oklab(45.46%, -0.026, -0.31))[Tabula 8B] Fine-tuning existing LLM (Llama 3-8B) on tabular data @gardner2024large

    #uncover(2)[
      - Allow ICL with few examples.
      - But requires large computational resources and is outperformed when number of samples grows.
    ]
  ][
    #figure(image("img/flexible_models/tabula8B.png", width: 80%))
  ]
]


#slide(title: "Nuance: recent work using deep learning for tabular data")[
  #grid(columns: (1fr, 1fr), gutter: 3mm)[
    === Transferable components tailored to tabular data

    - CARTE: tailored learning components such as `{key:value}` representations  @kim2024carte
    - TABICL: Combine tailored components and pretraining on synthetic data @qu2025tabicl
    - @qu2025tabicl Figure 5:\ Benchmark accuracy results and train times on 200 classification datasets.
  ][
    #figure(image("img/flexible_models/tabicl.png", width: 80%))
  ]
]

== Coding with LLMs

// Adapted from the talk "Grands modèles de langage (LLM) pour le code" (2027-01-14),
// itself inspired by C. Couralet (SSPLab), "Un harnais pour agents de code", SSPHub, Dec. 2026.

#slide(title: [Writing code with an LLM: three shifts @couralet2026harnais])[
  #let age(title, date, image-path) = align(center)[
    *#title* \
    #text(size: 0.7em)[#date]
    #v(0.2em)
    #image(image-path, width: 90%)
  ]

  #grid(
    columns: (1fr, 1fr, 1fr),
    gutter: 1em,
    age([Autocompletion], [2021 · GitHub Copilot], "img/flexible_models/trois_ages_autocompletion.png"),
    age([Chat], [late 2022 · ChatGPT], "img/flexible_models/trois_ages_chat.png"),
    age([Agent], [2025 · Claude Code, OpenCode…], "img/flexible_models/trois_ages_agent.png"),
  )

  At each step, the LLM is the same, but the context and the tools change.
]

// Step 1: quote; step 2: LLM + Prompt + illustration; step 3: Harness + equation
#slide(title: [Definitions])[
  // Wikipedia wording ("Intelligent agent"), after Russell & Norvig (2003), ch. 2
  #text(size: 0.85em)[#quote(block: true)[
    *Intelligent agent*: an entity that perceives its environment, acts autonomously to achieve goals, and improves its performance by acquiring knowledge. @russell2003artificial
  ]]
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 1.5em,
    align: top,
    [
      #set text(size: 0.75em)
      #set par(justify: false)
      #uncover("2-")[
        In practice:
        - *#llm-model[Large Language Model (LLM), or model]*: generative AI, predicts the continuation of a text
        - *#text(fill: c-prompt)[Prompt]*: text sent to the model (instructions, context, question)
      ]
      #uncover("3-")[
        - *#llm-harness[Harness]*: software linking the LLM to the execution environment (files, terminal, tools)

        #align(center)[#text(size: 1.2em)[*Agent* = *#llm-harness[harness]* + *#llm-model[model]*]]
      ]
    ],
    uncover("2-")[
      #next-token(
        [Every quarter, Insee publishes the rate of],
        (
          ("unemployment", 0.62),
          ("growth", 0.17),
          ("poverty", 0.08),
          ("births", 0.05),
          ("…", 0.08),
        ),
      )
      #align(center, text(
        size: 0.5em,
        fill: gray,
      )[Illustrative probabilities. The chosen word is appended to the text, and the process repeats.])
    ],
  )
]

// Diagram redrawn after slide 9 of Couralet (2026), "OpenCode" replaced by "Harness".
// The components passed as arguments are highlighted in orange (current step).
#let agent-diagram(..active) = {
  let a = active.pos()
  let outline-of(name, color) = if name in a { 3pt + orange } else { 1pt + color }
  let fill-of(name, color) = if name in a { color.lighten(60%) } else { color.lighten(85%) }
  let label(t, c) = [*#text(fill: c)[#t]*]
  // positions: LLM on top, harness in the middle (wide), user and tools side by side at the bottom
  let p-llm = (0.5, 0)
  let p-harness = (0.5, 1)
  let p-user = (0, 2)
  let p-tools = (1, 2)
  set text(size: 0.8em)
  diagram(
    spacing: (4em, 4em),
    node-corner-radius: 6pt,
    node-inset: 0.7em,
    edge-stroke: 1.2pt + gray.darken(20%),
    label-size: 0.9em,
    node(
      p-llm,
      label("LLM", white),
      fill: c-model,
      stroke: outline-of("llm", c-model),
      width: 8em,
      height: 2.5em,
      name: <llm>,
    ),
    node(
      p-harness,
      label("Harness", white),
      fill: c-harness,
      stroke: outline-of("harness", c-harness),
      width: 19em,
      height: 2.5em,
      name: <harness>,
    ),
    node(
      p-user,
      label("User", black),
      fill: fill-of("user", gray),
      stroke: outline-of("user", gray),
      width: 8.5em,
      height: 4em,
    ),
    node(
      p-tools,
      [#label("Tools", black) \ #text(size: 0.85em)[terminal, files, _skills_]],
      fill: fill-of("tools", gray),
      stroke: outline-of("tools", gray),
      width: 8.5em,
      height: 4em,
    ),
    // straight arrows, two per link (there and back); snap-to connects to the harness edge
    edge(p-harness, p-llm, "-|>", shift: 6pt, label-side: left, [context]),
    edge(p-llm, p-harness, "-|>", shift: 6pt, label-side: left, [answer or \ tool call]),
    edge(p-user, (0, 1), "-|>", shift: 6pt, label-side: left, snap-to: (auto, <harness>), [request]),
    edge((0, 1), p-user, "-|>", shift: 6pt, label-side: left, snap-to: (<harness>, auto), [answer]),
    edge((1, 1), p-tools, "-|>", shift: 6pt, label-side: left, snap-to: (<harness>, auto), [runs]),
    edge(p-tools, (1, 1), "-|>", shift: 6pt, label-side: left, snap-to: (auto, <harness>), [result]),
  )
}

// Worked example: main steps of an OpenCode session (16/12/2026)
// "Table 1, Insee agricultural production" (model qwen4-35b-moe, 21 tool calls).
#let agent-trace(code) = block(
  width: 100%,
  breakable: false,
  inset: 0.5em,
  radius: 4pt,
  fill: rgb("#1e1e2e"),
)[#set text(size: 1.05em, fill: rgb("#e0e0e0")); #no-codly(raw(code, block: true))]

#slide(title: [What is an agent?], composer: (1.1fr, 1fr))[
  #box(height: 85%)[#align(center + horizon)[
    #only(1)[#agent-diagram("user")]
    #only(2)[#agent-diagram("harness")]
    #only(3)[#agent-diagram("llm")]
    #only(4)[#agent-diagram("tools")]
    #only(5)[#agent-diagram("harness", "llm", "tools")]
    #only(6)[#agent-diagram("user")]
  ]]
][
  #set text(size: 0.6em)
  #set par(justify: false)
  #block(height: 100%)[#align(top)[
    + The *user* makes a request
    #uncover("2-")[
      + The *#llm-harness[harness]* assembles the context: system prompt, `AGENTS.md`, description of the tools and _skills_, history
    ]
    #uncover("3-")[
      + The *#llm-model[LLM]* predicts the continuation: an answer, or a tool call request. *It runs nothing.*
    ]
    #uncover("4-")[
      + The harness *runs the tool* (terminal, file read, _skill_) and appends the result to the context
    ]
    #uncover("5-")[+ *Loop* (2 → 4): the model rereads the whole context at each turn (this is where it gets costly)]
    #uncover("6-")[+ When the LLM stops calling tools, the *answer* goes back to the user]

    #v(0.4em)
    #text(size: 0.8em, fill: gray)[Worked example: an OpenCode session]
    #only(1)[#agent-trace(
      "> Plot Supplementary Table 1 − Change in
  agricultural production volumes from 2019
  to 2026, at basic prices, from this url:
  https://www.insee.fr/fr/statistiques/9200790",
    )]
    #only(2)[#agent-trace(
      "context = system prompt + AGENTS.md
        + tools: shell, read, grep, write…
        + skills: insee-public-data, …
        + the request",
    )]
    #only(3)[#agent-trace("LLM -> skill(\"insee-public-data\")
LLM -> shell: curl https://www.insee.fr/…/9200790")]
    #only(4)[#agent-trace("[denied] curl: Permission denied
[ok]     Invoke-WebRequest -> insee_page.html")]
    #only(5)[#agent-trace(
      "grep insee_page.html   -> link ip2142.xlsx
Invoke-WebRequest      -> ip2142.xlsx
python: reads « Tableau complémentaire 1 »
        encoding error -> fixes, reruns
write plot_tabcomp1.py, then runs it
read  the output PNG -> checks the rendering
             … 21 tool calls in total",
    )]
    #only(6)[
      // Figure produced by the agent
      #align(center)[#box(stroke: 0.5pt + gray, image(
        "img/flexible_models/insee_ip2142_tabcomp1_production_agricole_volumes.png",
        height: 52%,
      ))]
    ]
  ]]
]

#slide(title: [Try it: OpenCode on the SSP Cloud], composer: (1fr, 1.3fr))[
  #set par(justify: false)
  #set text(size: 0.8em)
  - *OpenCode*: an open-source harness, a coding agent in the terminal
  - Works with *open-weight models* (eg. Qwen) served by *SSP Hub* on the SSP Cloud: #link("https://llm.lab.sspcloud.fr")[llm.lab.sspcloud.fr]
][
  #align(center + horizon)[#image("img/flexible_models/opencode.png", width: 100%)]
]

#slide(title: [Configuration on the SSP Cloud (Onyxia)])[
  #set par(justify: false)
  #set text(size: 0.8em)
  - *Setup*: in Onyxia, _My account_ #sym.arrow _AI_: choose the models used by OpenCode (and Continue) in your services #h(0.3em) #link("https://docs.onyxia.sh/admin-doc/ai-integration")[Onyxia documentation]
  - *Benchmark of tools* and OpenCode on the SSP Cloud: #link("https://ssphub.fr/event/2026-12-network-day/#atelier-de-partage-le-vibecoding---benchmark-sur-les-tools-et-opencode-sur-sspcloud-insee")[presentation by Cédric Couralet (SSPLab)] @couralet2026harnais

  #align(center)[#box(stroke: 0.5pt + gray, image("img/flexible_models/onyxia_ai_providers.jpg", height: 58%))]
  #align(center, text(size: 0.6em, fill: gray)[Source: #link("https://docs.onyxia.sh/admin-doc/ai-integration")[docs.onyxia.sh]])
]


#slide(title: [When should you delegate to AI models?])[
  #align(center)[#box(stroke: 0.5pt + gray, image("img/flexible_models/ai_delegation_matrix.jpg", height: 62%))]
  #align(center, text(size: 0.6em, fill: gray)[Source: #link("https://paulgp.substack.com/p/will-ai-replace-rasprofessorseconomists")[Paul Goldsmith-Pinkham, _Will AI Replace RAs/Professors/Economists?_]])
]

= Python hands-on

#slide(title: [To your notebooks 🧑‍💻!])[
  == 2a) Hyper-parameters selection for flexible models
  - url: https://straymat.github.io/causal-ml-course/practical_sessions.html
]


#let bibliography = bibliography("biblio.bib", style: "apa")

#set align(left)
#set text(size: 20pt, style: "italic")
#slide[
  #bibliography
]

#set text(size: 22pt, style: "normal")

#new-section-slide("Supplementary materials")

#slide(title: "Other well known families of models")[

  == Generalized linear models
  Link an OLS ($X beta$) to the parameters of various probability distributions.\
  Examples: Poisson regression (for count data), logistic regression.

  #pause
  == Kernels: support vector machines, gaussian processes
  Local methods with appropriate basis functions (kernels).\
  Kernels are often chosen with expert knowledge.
]

#slide(title: "Backpropagation: the equations")[
  #only(1)[#metadata("backprop-details") <backprop-details>]
  #set par(justify: false)
  #set text(size: 0.85em)
  - Minimize the empirical risk by *(stochastic) gradient descent* on mini-batches:
  #eq(
    size: 1.1em,
  )[$theta arrow.l theta - eta nabla_theta cal(L)(theta)$ #h(1em) with $cal(L)(theta) = 1/n sum_(i=1)^n l(y_i, f_theta (x_i))$]

  #pause
  - Backpropagation @rumelhart1986learning: the *chain rule*, applied layer by layer from the output to the input
    + *Forward pass*: compute and store $z^((l)) = W^((l)) h^((l-1)) + b^((l))$, $h^((l)) = sigma(z^((l)))$ and the loss
    + *Backward pass*: with $delta^((l)) = partial cal(L) \/ partial z^((l))$,
      $
        delta^((l-1)) = ((W^((l)))^T delta^((l))) dot.o sigma'(z^((l-1))) #h(2em) (partial cal(L)) / (partial W^((l))) = delta^((l)) (h^((l-1)))^T
      $

  #pause
  - One backward pass costs about one forward pass, whatever the number of parameters.
  - In practice, *automatic differentiation* (PyTorch, JAX): every layer must be differentiable.
]
