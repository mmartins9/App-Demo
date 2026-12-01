"""Loan Default Explorer: Streamlit app for the ITEC 3040 Group D loan default project.

Reads the files saved by section 10 of ITEC3040_GroupD_v6.ipynb: models.joblib and the data folder.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

st.set_page_config(page_title='Loan Default Explorer', page_icon='📊', layout='wide')

HERE = Path(__file__).parent
TARGET = 'loan_status'
MODEL_NAMES = ['Logistic regression', 'Decision tree', 'Random forest']
BLUE, ORANGE, AQUA, GREY = '#338ced', '#e76624', '#00a888', '#9aa0a6'
MODEL_COLORS = dict(zip(MODEL_NAMES, [BLUE, ORANGE, AQUA]))
LABELS = {
    'person_age': 'Age',
    'person_income': 'Annual income ($)',
    'person_home_ownership': 'Home ownership',
    'person_emp_length': 'Years employed',
    'loan_intent': 'Loan purpose',
    'loan_grade': 'Loan grade',
    'loan_amnt': 'Loan amount ($)',
    'loan_int_rate': 'Interest rate (%)',
    'loan_percent_income': 'Loan-to-income ratio',
    'cb_person_default_on_file': 'Prior default on file',
    'cb_person_cred_hist_length': 'Credit history (years)',
}
NUMERIC = ['person_age', 'person_income', 'person_emp_length', 'loan_amnt', 'loan_int_rate',
           'loan_percent_income', 'cb_person_cred_hist_length']
CATEGORICAL = ['person_home_ownership', 'loan_intent', 'loan_grade', 'cb_person_default_on_file']
INPUTS = [c for c in LABELS if c != 'loan_percent_income']   # the form's inputs; the ratio is calculated
BANDS = ['<10%', '10-20%', '20-30%', '30-40%', '40%+']   # the notebook's loan-to-income bands (figure 10)
NICE = {'DEBTCONSOLIDATION': 'Debt consolidation', 'HOMEIMPROVEMENT': 'Home improvement', 'Y': 'Yes', 'N': 'No'}


def nice(value):
    """Readable version of a category code, e.g. HOMEIMPROVEMENT -> Home improvement, Y -> Yes."""
    return NICE.get(value, value.capitalize() if len(value) > 1 else value)


# ---------------------------------------------------------------- data and models
@st.cache_data
def load_data():
    folder = HERE / 'data'
    return [pd.read_csv(folder / f'{name}.csv')
            for name in ['loans_clean', 'test_predictions', 'validation_results', 'feature_importance_rf']]


@st.cache_resource
def load_models():
    return joblib.load(HERE / 'models.joblib')


loans, test, validation, importance = load_data()
bundle = load_models()
models = bundle['models']
FEATURES = list(models['Random forest'].feature_names_in_)
overall_rate = loans[TARGET].mean()
typical = {c: loans[c].median() for c in NUMERIC} | {c: loans[c].mode()[0] for c in CATEGORICAL}


@st.cache_data(show_spinner=False)
def predict(model_name, rows):
    return models[model_name].predict_proba(rows)[:, 1]


def borrower_rows(borrowers):
    """Model-ready rows: loan-to-income from the entered income, then the training income cap."""
    rows = pd.DataFrame(borrowers)
    rows['loan_percent_income'] = (rows['loan_amnt'] / rows['person_income']).round(2)
    rows['person_income'] = rows['person_income'].clip(upper=bundle['income_cap'])
    return rows[FEATURES]


def scores(y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    return {'Accuracy': accuracy_score(y, pred), 'Precision': precision_score(y, pred, zero_division=0),
            'Recall': recall_score(y, pred, zero_division=0), 'F1': f1_score(y, pred, zero_division=0),
            'ROC AUC': roc_auc_score(y, prob)}


def bounds(column):
    return loans[column].min().item(), loans[column].max().item()


def pretty_feature(name):
    if name.startswith('missingindicator_'):
        return f"{LABELS[name.removeprefix('missingindicator_')]} is blank"
    for column in CATEGORICAL:
        if name.startswith(column + '_'):
            return f"{LABELS[column]}: {nice(name.removeprefix(column + '_'))}"
    return LABELS[name]


# ---------------------------------------------------------------- sidebar filters
FILTER_DEFAULTS = {
    'age': (int(loans['person_age'].min()), int(loans['person_age'].max())),
    'income': (int(loans['person_income'].min()), int(np.ceil(loans['person_income'].max() / 1000) * 1000)),
    'ratio': (0.0, float(loans['loan_percent_income'].max())),
    'home': sorted(loans['person_home_ownership'].unique()),
    'purpose': sorted(loans['loan_intent'].unique()),
    'grade': sorted(loans['loan_grade'].unique()),
    'prior': 'All',
}
for key, value in FILTER_DEFAULTS.items():
    st.session_state.setdefault(key, value)
st.session_state.setdefault('threshold', float(bundle['threshold']))


def reset_filters():
    for key, value in FILTER_DEFAULTS.items():
        st.session_state[key] = value


def filter_loans(data):
    s = st.session_state
    low_ratio, high_ratio = (round(v, 2) for v in s.ratio)
    keep = (data['person_age'].between(*s.age) & data['person_income'].between(*s.income)
            & data['loan_percent_income'].between(low_ratio, high_ratio)
            & data['person_home_ownership'].isin(s.home) & data['loan_intent'].isin(s.purpose)
            & data['loan_grade'].isin(s.grade))
    if s.prior != 'All':
        keep &= data['cb_person_default_on_file'] == s.prior
    return data[keep]


with st.sidebar:
    st.header('Cohort filters')
    st.caption('Applies to the Explore cohort and Model results tabs.')
    st.button('Reset filters', on_click=reset_filters, width='stretch')
    st.slider('Age', *FILTER_DEFAULTS['age'], key='age')
    st.slider('Income ($)', *FILTER_DEFAULTS['income'], step=1000, key='income')
    st.slider('Loan-to-income ratio', *FILTER_DEFAULTS['ratio'], step=0.01, key='ratio')
    st.multiselect('Home ownership', FILTER_DEFAULTS['home'], format_func=nice, key='home')
    st.multiselect('Loan purpose', FILTER_DEFAULTS['purpose'], format_func=nice, key='purpose')
    st.multiselect('Loan grade', FILTER_DEFAULTS['grade'], key='grade')
    st.radio('Prior default on file', ['All', 'Y', 'N'], format_func=nice, horizontal=True, key='prior')
    st.divider()
    threshold = st.slider('Decision threshold', 0.05, 0.95, step=0.01, key='threshold',
                          help='A loan counts as a predicted default when its probability is at or above this. '
                               'The app starts at 0.64, the random forest\'s best F1 on the validation set. '
                               'At 0.50 the test scores match the notebook\'s main test table.')


# ---------------------------------------------------------------- charts
def rate_chart(data, column, title, horizontal=False):
    """Default rate for each value of a column, with the overall rate as a dotted line."""
    table = data.groupby(column, observed=True)[TARGET].agg(rate='mean', loans='size').reset_index()
    table[column] = table[column].astype(str).map(nice)
    rate_axis = {'title': 'Default rate', 'tickformat': '.0%',
                 'range': [0, 1.05 * max(table['rate'].max(), overall_rate)]}
    if horizontal:
        fig = px.bar(table, x='rate', y=column, orientation='h', title=title, text_auto='.0%',
                     custom_data=['loans'], color_discrete_sequence=[ORANGE])
        fig.add_vline(x=overall_rate, line_dash='dot', line_color=GREY)
        fig.update_layout(xaxis=rate_axis, yaxis={'title': None, 'autorange': 'reversed'})
        hover = '%{y}<br>Default rate %{x:.1%}'
    else:
        fig = px.bar(table, x=column, y='rate', title=title, text_auto='.0%', custom_data=['loans'],
                     color_discrete_sequence=[ORANGE])
        fig.add_hline(y=overall_rate, line_dash='dot', line_color=GREY)
        fig.update_layout(xaxis_title=None, yaxis=rate_axis)
        hover = '%{x}<br>Default rate %{y:.1%}'
    fig.update_traces(textposition='inside', insidetextanchor='end', textangle=0, insidetextfont_color='white',
                      hovertemplate=hover + '<br>%{customdata[0]:,} loans<extra></extra>')
    fig.update_layout(height=360, uniformtext={'minsize': 10, 'mode': 'hide'})
    return fig


def gauge(prob, threshold, color):
    fig = go.Figure(go.Indicator(
        mode='gauge+number', value=100 * prob, domain={'x': [0, 1], 'y': [0, 1]},
        number={'suffix': '%', 'valueformat': '.1f', 'font': {'size': 44}},
        title={'text': 'Predicted probability of default', 'font': {'size': 16}},
        gauge={'axis': {'range': [0, 100]}, 'bar': {'color': color},
               'threshold': {'line': {'color': GREY, 'width': 4}, 'thickness': 0.9,
                             'value': 100 * threshold}}))
    fig.update_layout(height=280, margin={'t': 60, 'b': 10, 'l': 40, 'r': 40})
    return fig


# ---------------------------------------------------------------- tabs
def show_explore(cohort):
    rate = cohort[TARGET].mean()
    avg_rate = cohort['loan_int_rate'].mean()
    cols = st.columns(5)
    cols[0].metric('Borrowers in cohort', f'{len(cohort):,}',
                   help=f'Loans that match the sidebar filters, out of {len(loans):,} after cleaning.')
    cols[1].metric('Default rate', f'{rate:.1%}', delta_color='inverse',
                   delta=f'{100 * (rate - overall_rate):+.1f} pts vs all' if len(cohort) < len(loans) else None)
    cols[2].metric('Avg loan', f"${cohort['loan_amnt'].mean():,.0f}")
    cols[3].metric('Avg interest rate', f'{avg_rate:.1f}%' if pd.notna(avg_rate) else 'n/a')
    cols[4].metric('Median income', f"${cohort['person_income'].median():,.0f}")

    st.subheader('Hypothesis checks')
    st.caption(f'Default rate in each group of the cohort. The dotted line is the overall rate for all loans '
               f'({overall_rate:.0%}).')
    left, right = st.columns(2, gap='large')
    left.plotly_chart(rate_chart(cohort, 'loan_grade', 'H3: default rate by loan grade'))
    right.plotly_chart(rate_chart(cohort, 'cb_person_default_on_file', 'H2: default rate by prior default'))

    left, right = st.columns(2, gap='large', vertical_alignment='bottom')
    bands = pd.cut(cohort['loan_percent_income'], [0, 0.1, 0.2, 0.3, 0.4, np.inf], right=False, labels=BANDS)
    left.plotly_chart(rate_chart(cohort.assign(ratio_band=bands), 'ratio_band', 'H1: default rate by loan-to-income'))
    with right:
        column = st.selectbox('Compare by', ['loan_intent', 'person_home_ownership'], format_func=LABELS.get)
        st.plotly_chart(rate_chart(cohort, column, f'Default rate by {LABELS[column].lower()}', horizontal=True))

    st.subheader('Distributions')
    column = st.selectbox('Variable', NUMERIC, index=1, format_func=LABELS.get)
    values = cohort[[column, TARGET]].dropna()
    low, high = values[column].quantile([0.01, 0.99])
    shown = values[values[column].between(low, high)].assign(Outcome=values[TARGET].map({0: 'Repaid', 1: 'Defaulted'}))
    if shown.empty:
        st.info('No values to show for this cohort.')
    else:
        fig = px.histogram(shown, x=column, color='Outcome', histnorm='percent', barmode='overlay', opacity=0.65, nbins=40,
                           color_discrete_map={'Repaid': BLUE, 'Defaulted': ORANGE},
                           category_orders={'Outcome': ['Repaid', 'Defaulted']}, labels={column: LABELS[column]})
        fig.update_layout(height=380, yaxis_title='% of loans in each outcome')
        st.plotly_chart(fig)
        st.caption('Each outcome adds up to 100%, so the shapes compare fairly even though repaid loans outnumber '
                   'defaults. The chart shows the 1st to 99th percentile so a few extreme values do not squash it.')

    with st.expander('View / download cohort data'):
        st.dataframe(cohort, hide_index=True)
        st.download_button('Download cohort CSV', cohort.to_csv(index=False), 'cohort.csv', 'text/csv')


def show_results(threshold):
    feature_set = st.radio('Feature set', ['Full', 'Application-only'], horizontal=True,
                           help='Application-only leaves out loan grade and interest rate, '
                                'which the lender sets after reviewing the application.')
    scored = filter_loans(test)
    st.markdown(f'Models were trained on 60% of the loans, chosen on a 20% validation set, and are scored here on '
                f'the **held-out 20% test set** ({len(test):,} loans). The cohort filters narrow that test set to '
                f'**{len(scored):,} loans**.')
    if scored[TARGET].nunique() < 2:
        st.warning('Scoring needs both repaid and defaulted loans in the cohort. Widen the filters.')
        return

    y = scored[TARGET]
    prob = {name: scored[f'{feature_set}: {name}'] for name in ['Baseline (majority class)'] + MODEL_NAMES}
    table = pd.DataFrame({name: scores(y, p, threshold) for name, p in prob.items()}).T.rename_axis('Model')
    top = table.loc[MODEL_NAMES, 'ROC AUC'].idxmax()

    st.subheader(f'Performance at threshold {threshold:.2f}')
    st.dataframe(table.style.format('{:.3f}').apply(
        lambda row: ['background-color: rgba(0, 168, 136, 0.25)' if row.name == top else '' for _ in row], axis=1))
    rf, lr = table.loc['Random forest', 'ROC AUC'], table.loc['Logistic regression', 'ROC AUC']
    st.markdown(f"**H4 on this cohort** (ensembles beat logistic regression): random forest ROC AUC {rf:.3f} vs "
                f"logistic regression {lr:.3f}, so H4 {'holds' if rf > lr else 'does not hold'} here. "
                f"Top model here: {top}.")

    left, right = st.columns(2, gap='large')
    with left:
        fig = go.Figure()
        for name in MODEL_NAMES:
            fpr, tpr, _ = roc_curve(y, prob[name])
            fig.add_scatter(x=fpr, y=tpr, mode='lines', name=f"{name} ({table.loc[name, 'ROC AUC']:.3f})",
                            line={'color': MODEL_COLORS[name], 'width': 2})
        fig.add_scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random guessing',
                        line={'color': GREY, 'dash': 'dot', 'width': 1})
        fig.update_layout(title='ROC curves', xaxis_title='False positive rate', yaxis_title='True positive rate',
                          height=430, legend={'x': 0.98, 'y': 0.02, 'xanchor': 'right', 'yanchor': 'bottom'})
        st.plotly_chart(fig)
    with right:
        chosen = st.selectbox('Confusion matrix for', MODEL_NAMES, index=2)
        matrix = confusion_matrix(y, (prob[chosen] >= threshold).astype(int), labels=[0, 1])
        fig = px.imshow(matrix, text_auto=',d', x=['Predicted repaid', 'Predicted default'],
                        y=['Actually repaid', 'Actually defaulted'], color_continuous_scale=['#16263b', BLUE])
        fig.update_traces(textfont={'size': 18, 'color': 'white'})
        fig.update_layout(height=360, coloraxis_showscale=False, title=f'{chosen} at threshold {threshold:.2f}')
        st.plotly_chart(fig)

    st.subheader('Validation set (used to choose the model and threshold)')
    chosen_set = validation[validation['Feature set'] == feature_set].drop(columns='Feature set')
    st.dataframe(chosen_set.set_index('Model').style.format('{:.3f}'))
    st.caption('Fixed results from the notebook, so the filters do not change them. The random forest had the '
               'highest validation ROC AUC in both feature sets, and on the Full set its F1 peaked at threshold '
               f"{bundle['threshold']:.2f}.")

    st.subheader('What drives the model? (random forest, Full set)')
    top15 = importance.head(15).assign(Input=lambda d: d['feature'].map(pretty_feature))
    fig = px.bar(top15, x='importance', y='Input', orientation='h', color_discrete_sequence=[AQUA])
    fig.update_layout(height=480, yaxis={'autorange': 'reversed', 'title': None},
                      xaxis_title='Importance (share of the forest\'s impurity decrease)')
    st.plotly_chart(fig)
    st.caption('From the notebook (figure 16). High importance means the forest leans on that input to predict '
               'default; it does not mean the input causes default.')


def show_predict(threshold):
    st.write('Enter a hypothetical borrower to see the predicted probability of default.')
    form_col, result_col = st.columns([1, 1.1], gap='large')
    with form_col:
        with st.form('borrower'):
            a, b = st.columns(2)
            borrower = {
                'person_age': a.number_input('Age', *bounds('person_age'), 30),
                'person_income': b.number_input('Annual income ($)', *bounds('person_income'), 60000, step=1000),
                'person_home_ownership': a.selectbox('Home ownership', FILTER_DEFAULTS['home'], format_func=nice,
                                                     index=FILTER_DEFAULTS['home'].index('RENT')),
                'person_emp_length': b.number_input('Years employed', *bounds('person_emp_length'), 4.0, step=1.0),
                'loan_intent': a.selectbox('Loan purpose', FILTER_DEFAULTS['purpose'], format_func=nice),
                'loan_grade': b.selectbox('Loan grade', FILTER_DEFAULTS['grade'],
                                          index=FILTER_DEFAULTS['grade'].index('C')),
                'loan_amnt': a.number_input('Loan amount ($)', *bounds('loan_amnt'), 10000, step=500),
                'loan_int_rate': b.number_input('Interest rate (%)', *bounds('loan_int_rate'), 11.0, step=0.25),
                'cb_person_default_on_file': a.selectbox('Prior default on file', ['N', 'Y'], format_func=nice),
                'cb_person_cred_hist_length': b.number_input('Credit history (years)',
                                                             *bounds('cb_person_cred_hist_length'), 5),
            }
            if st.checkbox('Years employed unknown'):
                borrower['person_emp_length'] = np.nan
            if st.checkbox('Interest rate unknown'):
                borrower['loan_int_rate'] = np.nan
            st.form_submit_button('Predict', type='primary', width='stretch')

        ratio = borrower['loan_amnt'] / borrower['person_income']
        st.caption(f'Loan-to-income is calculated automatically: {ratio:.0%}')
        if ratio > loans['loan_percent_income'].max():
            st.warning('No loan in the data is this large relative to income, so treat the result with care.')

    # Row 0 is the borrower; each later row swaps one input for the typical value
    rows = borrower_rows([borrower] + [{**borrower, column: typical[column]} for column in INPUTS])
    probs = {name: predict(name, rows) for name in MODEL_NAMES}

    with result_col:
        chosen = st.selectbox('Model used for the headline result', MODEL_NAMES, index=2)
        p = probs[chosen][0]
        st.plotly_chart(gauge(p, threshold, MODEL_COLORS[chosen]))
        message = (f'at the {threshold:.0%} threshold (grey mark on the gauge). '
                   f'Baseline default rate in the data: {overall_rate:.0%}.')
        if p >= threshold:
            st.error(f'**Higher risk:** predicted to default {message}')
        else:
            st.success(f'**Lower risk:** predicted to repay {message}')

        st.markdown('**Do the models agree?**')
        agree = pd.DataFrame({'Model': MODEL_NAMES, 'P(default)': [probs[m][0] for m in MODEL_NAMES]})
        fig = px.bar(agree, x='P(default)', y='Model', orientation='h', color='Model',
                     color_discrete_map=MODEL_COLORS, text_auto='.1%')
        fig.update_traces(textposition='outside', cliponaxis=False)
        fig.add_vline(x=threshold, line_dash='dot', line_color=GREY, annotation_text=f'threshold {threshold:.2f}',
                      annotation_position='top')
        fig.update_layout(height=220, margin={'t': 30, 'b': 10}, showlegend=False, yaxis_title=None,
                          xaxis={'range': [0, 1], 'tickformat': '.0%'})
        st.plotly_chart(fig)

    st.subheader('Why? Effect of each input vs. a typical borrower')
    effects = pd.DataFrame({'Input': [LABELS[c] for c in INPUTS], 'Change': 100 * (p - probs[chosen][1:])})
    effects['Direction'] = np.where(effects['Change'] >= 0, 'Raises risk', 'Lowers risk')
    effects = effects.sort_values('Change')
    fig = px.bar(effects, x='Change', y='Input', orientation='h', color='Direction', text_auto='+.1f',
                 color_discrete_map={'Raises risk': ORANGE, 'Lowers risk': BLUE},
                 category_orders={'Direction': ['Raises risk', 'Lowers risk']})
    fig.update_layout(height=400, margin={'t': 20}, yaxis={'categoryorder': 'array',
                                                            'categoryarray': list(effects['Input']), 'title': None},
                      xaxis_title='Change in predicted default probability (percentage points)',
                      legend_title_text=None)
    st.plotly_chart(fig)
    st.caption(f'Each bar compares this borrower with the same borrower given a typical value for that one '
               f'input: the median, or the most common category. Inputs with no bar already match the typical '
               f'borrower. Inputs interact, so the bars do not add up to the total. Model: {chosen}.')


def show_about():
    st.markdown(f"""
**Data:** {len(loans):,} loans after cleaning (exact duplicates removed, ages over 100 removed, impossible
employment lengths blanked), from the Kaggle *Loan Approval Prediction* dataset. Missing employment length and
interest rate are filled with the training median inside each model pipeline, with a flag column marking each
blank. Incomes above the training 99.9th percentile (\\${bundle['income_cap']:,.0f}) are capped before modelling.

**Models:** a majority-class baseline, logistic regression, a decision tree and a random forest, all but the
baseline with balanced class weights. They were trained on 60% of the loans, compared on a 20% validation set and
scored once on the held-out 20% test set. The random forest had the highest validation ROC AUC, and
{bundle['threshold']:.2f} gave its best validation F1, so the threshold starts there. The Predict tab uses the same three models refit on the
training plus validation loans.

**Responsible use**
- Age is a protected ground under human rights law, and home ownership can stand in for other protected traits,
  so a real lender would need a fairness review.
- Loan grade and interest rate come from the lender's own risk review, so the Full models partly re-learn that
  judgement. Pick Application-only on the Model results tab to see how the models do without them.
- The data only holds loans that were made, so it says nothing about applicants who were turned down
  (selection bias).
- Every renter whose loan was more than 30.5% of income defaulted. A pattern that clean suggests the data may be
  simulated, so the scores may be optimistic.
- The charts show associations, not causes, and predictions are probabilities from past patterns, not
  guarantees about any individual.
""")


st.title('Loan Default Explorer')
st.caption('Educational decision-support tool. Not for real lending decisions.')
explore_tab, results_tab, predict_tab, about_tab = st.tabs(
    ['Explore cohort', 'Model results', 'Predict a borrower', 'About & limits'])

with explore_tab:
    cohort = filter_loans(loans)
    if cohort.empty:
        st.warning('No loans match these filters. Widen them or press Reset filters.')
    else:
        show_explore(cohort)
with results_tab:
    show_results(threshold)
with predict_tab:
    show_predict(threshold)
with about_tab:
    show_about()
