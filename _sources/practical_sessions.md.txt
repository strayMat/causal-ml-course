# Jupyter notebooks for practical sessions

## How to run the notebooks

1. **Fork the repository on GitHub.** Create your own fork of
   [`strayMat/causal-ml-course`](https://github.com/strayMat/causal-ml-course)
   so that you can save your work and changes.

2. **Connect your GitHub account on the SSP Cloud Datalab.**
   Follow the instructions in the
   [Datalab documentation](https://www.sspcloud.fr/document?path=SSPCloud%E2%90%A3Documentation%E2%80%BAUsing%E2%90%A3the%E2%90%A3Datalab%E2%80%BAVersion%E2%90%A3control)
   to link your GitHub account (Onyxia *Mon compte* → *Git* tab).

   ```{image} _static/datalab_connect.png
   :alt: Connecting a GitHub profile in the SSP Cloud Datalab
   :width: 80%
   ```

3. **Clone your fork when launching a service.**
   When starting an interactive service, select your GitHub profile and your
   fork in the *Git* section; you can save your service configuration to clone
   the fork automatically at every launch.

   ```{image} _static/clone_depot.png
   :alt: Selecting the GitHub profile and repository when launching a service
   :width: 80%
   ```

4. **Launch Opencode.** Once the service has started, run a new terminal and type the cmd `opencode` 


## 1a) Introduction to scikit-learn

- Introduction to scikit-learn (`notebooks/1a_penalized_linear_models_sklearn_intro.ipynb`)


## 1b) Statistical learning and regularized linear models

- Common pitfalls in the interpretation of coefficients of linear models (`notebooks/1b_penalized_linear_models_practical_session.ipynb`)

## 2a) Hyper-parameters selection for flexible models

- Hyper-parameters selection for flexible models (`notebooks/2a_flexible_models_practical_session.ipynb`)

## 2b) Choice of learners for double machine learning

- Choice of learners for double machine learning (`notebooks/2b_flexible_models_double_ml_selecting_learner.ipynb`)

## 3a) Introduction to Directed Acyclic Graphs (DAGs)

- DAGs, valid and invalid adjustment sets (`notebooks/3a_dags_practical_session.ipynb`)

## 3b) Introduction to DoubleML

- Double ML Partial linear regression model (PLR), pratical example with the pension datasets and various sets of confounders (`notebooks/3b_dags_double_ml_pension.ipynb`)

## 4) Event studies: Causal methods for pannel data

- Conditional parallel trends on a real staggered panel (Walmart entry and local retail employment) (`notebooks/4a_did_conditional_parallel_trends_walmart.ipynb`)
