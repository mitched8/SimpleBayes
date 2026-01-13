# CLAUDE.md - AI Assistant Guide for SimpleBayes

## Repository Overview

**SimpleBayes** is an educational Streamlit application demonstrating Bayesian probability calculations through interactive examples. The application provides multiple scenarios ranging from simple medical tests to complex financial market analysis, all using Bayesian inference.

**Tech Stack:**
- **Framework:** Streamlit (web UI)
- **Data Science:** pandas, numpy, scipy, scikit-learn
- **Visualization:** matplotlib, seaborn, plotly
- **Financial Analysis:** yfinance, pandas_ta, mplfinance
- **Statistical Modeling:** statsmodels

**Key Features:**
- 6+ interactive Bayesian scenarios (Medical Test, Weather Prediction, Time Series, Sensitivity Analysis, Financial Markets)
- Real-world data integration (Iris dataset, EURUSD forex data)
- Pattern recognition (candlestick patterns, technical indicators)
- Advanced statistical analysis (change point detection, volatility analysis)

---

## Architecture Overview

### Directory Structure

```
SimpleBayes/
├── app.py                    # Main entry point (~1,548 lines)
├── requirements.txt          # Python dependencies
├── README.md                 # User-facing documentation
├── REFACTORING_PLAN.md       # Development roadmap
├── FINANCIAL_MARKETS_PLAN.md # Financial feature planning
│
├── scenarios/                # Feature modules
│   ├── __init__.py
│   ├── medical_test.py       # Basic Bayes theorem example
│   ├── weather_prediction.py # Evidence-based probability
│   ├── time_series.py        # Change point detection, forecasting
│   ├── sensitivity_analysis.py # Parameter robustness testing
│   └── financial_markets.py  # Forex technical analysis
│
├── utils/                    # Shared utility functions
│   ├── __init__.py
│   ├── bayes_utils.py        # Core Bayesian calculations
│   ├── market_utils.py       # Market data processing, technical indicators
│   └── pattern_recognition.py # Candlestick pattern detection
│
└── data/
    └── market_data/
        └── EURUSD_D1.csv     # Historical forex data (2009-present)
```

### Design Pattern: Plugin Architecture

Each scenario is a self-contained module with a `render_X()` function:

```python
# Pattern used across all scenarios
def render_scenario_name():
    """Main rendering function called from app.py"""
    st.header("Scenario Title")
    st.markdown("Explanation...")

    # 1. Input parameters via Streamlit widgets
    param1 = st.slider(...)
    param2 = st.number_input(...)

    # 2. Data fetching/generation
    data = fetch_or_generate_data()

    # 3. Bayesian calculation
    priors = {...}
    likelihoods = {...}
    posteriors = calculate_posterior(priors, likelihoods)

    # 4. Results display
    st.subheader("Results")
    st.dataframe(results_df)
    st.pyplot(fig)
```

**Main app.py dispatch:**

```python
scenario = st.sidebar.selectbox("Select Scenario", [...])

if scenario == "Medical Test":
    render_medical_test()
elif scenario == "Weather Prediction":
    render_weather_prediction()
# ... etc
```

---

## Key Conventions

### Naming Conventions

| Pattern | Purpose | Example |
|---------|---------|---------|
| `render_X()` | Streamlit UI rendering functions | `render_medical_test()` |
| `calculate_X()` | Computation functions returning results | `calculate_posterior()` |
| `detect_X()` | Pattern/condition detection | `detect_doji()`, `detect_hammer()` |
| `plot_X()` | Visualization creation | `plot_distributions()` |
| `get_X()` | Accessor/retrieval functions | `get_indicator_states()` |
| `identify_X()` | Identification/classification | `identify_candlestick_patterns()` |
| `fetch_X()` | Data fetching operations | `fetch_market_data()` |
| `generate_X()` | Data generation (synthetic) | `generate_beta_samples()` |

**Variable Naming:**

```python
# Bayesian components
priors, likelihoods, posteriors    # Core Bayes theorem components
prior_probs, likelihood_dict       # Alternative names

# Statistical measures
X_mean, X_std, X_dist             # Statistical descriptors
samples, credible_interval        # Distribution samples

# Data manipulation
data, df                          # DataFrames
window, rolling_window            # Window-based calculations
similar_periods_                  # Analysis results (trailing underscore)

# Conditions
condition_func, X_condition       # Callable/boolean conditions
```

### Code Style

**1. Function Signatures with Type Hints (Preferred but not universal):**

```python
def fetch_market_data(
    symbol: str,
    timeframe: str,
    start_date: str,
    end_date: str
) -> pd.DataFrame:
    """Fetch market data from CSV file"""
    ...
```

**2. Docstrings (Use NumPy-style):**

```python
def calculate_posterior(prior_probs, likelihoods):
    """
    Calculate posterior probabilities using Bayes' theorem

    Parameters:
    - prior_probs: Dictionary of hypotheses and their prior probabilities
    - likelihoods: Dictionary of likelihoods of data given each hypothesis

    Returns:
    - Dictionary of posterior probabilities
    """
    ...
```

**3. Error Handling Pattern:**

```python
# Defensive null checks
if data is None or data.empty:
    logger.warning("Empty or None data")
    return None

# File operations
try:
    data = pd.read_csv(file_path, ...)
except FileNotFoundError:
    logger.error(f"Data file not found: {file_path}")
    return None
except Exception as e:
    logger.error(f"Error reading data: {str(e)}", exc_info=True)
    return None

# Streamlit user-facing errors
if data is None or data.empty:
    st.error("Could not load data")
    st.warning("Please check the file path or try synthetic data.")
    return
```

**4. Streamlit Widget Pattern:**

```python
# Column-based layout
col1, col2 = st.columns(2)

with col1:
    param1 = st.slider("Label", min_val, max_val, default, step)

with col2:
    param2 = st.number_input("Label", min_val, max_val, default)

# Action buttons with spinners
if st.button("Run Analysis"):
    with st.spinner("Processing..."):
        results = expensive_calculation()
    st.success("Analysis complete!")
    st.dataframe(results.style.format({...}))
```

**5. Data Flow Pattern:**

```
User Input (Streamlit widgets)
    ↓
Input Transformation (ratios, date parsing)
    ↓
Data Fetching (CSV, synthetic generation)
    ↓
Feature Engineering (indicators, patterns, returns)
    ↓
Bayesian Calculation (priors → likelihoods → posteriors)
    ↓
Visualization (matplotlib, plotly)
    ↓
Display (st.dataframe, st.pyplot, st.plotly_chart)
```

---

## Core Utility Functions

### bayes_utils.py

**Three essential functions used across all scenarios:**

```python
from utils.bayes_utils import (
    calculate_posterior,      # Core Bayes theorem implementation
    generate_beta_samples,    # Beta distribution sampling
    calculate_credible_interval  # Percentile-based intervals
)

# Usage example
priors = {"Disease": 0.01, "No Disease": 0.99}
likelihoods = {"Disease": 0.95, "No Disease": 0.05}
posteriors = calculate_posterior(priors, likelihoods)
# Returns: {"Disease": 0.161, "No Disease": 0.839}
```

### market_utils.py

**Financial market data processing:**

```python
from utils.market_utils import (
    fetch_market_data,           # Load CSV data
    calculate_rsi,               # RSI indicator
    calculate_bollinger_bands,   # Bollinger Bands
    calculate_macd,              # MACD indicator
    calculate_moving_averages,   # SMAs
    get_indicator_states,        # Boolean states for conditions
    calculate_forward_returns    # Future returns for evaluation
)

# Usage example
data = fetch_market_data("EURUSD", "D1", "2020-01-01", "2024-01-01")
rsi = calculate_rsi(data, period=14)
bb_upper, bb_middle, bb_lower = calculate_bollinger_bands(data, period=20)
```

### pattern_recognition.py

**Candlestick pattern detection:**

```python
from utils.pattern_recognition import (
    detect_doji,           # Small body candles
    detect_hammer,         # Hammer pattern
    detect_engulfing,      # Engulfing pattern
    detect_morning_star,   # Morning star reversal
    detect_evening_star,   # Evening star reversal
    detect_pin_bar         # Pin bar pattern
)

# All functions return List[datetime] of pattern occurrences
doji_dates = detect_doji(data, threshold=0.1)
hammer_dates = detect_hammer(data, min_body_ratio=0.3)
```

---

## Adding New Features

### Adding a New Scenario

**Follow this step-by-step process:**

1. **Create scenario file** in `scenarios/` directory:

```bash
touch scenarios/my_new_scenario.py
```

2. **Implement the render function:**

```python
# scenarios/my_new_scenario.py
import streamlit as st
import pandas as pd
import numpy as np
from utils.bayes_utils import calculate_posterior

def render_my_new_scenario():
    """
    Render the My New Scenario analysis

    This scenario demonstrates [brief description]
    """
    st.header("My New Scenario")
    st.markdown("""
    [Detailed explanation of what this scenario demonstrates]
    """)

    # 1. Input parameters
    col1, col2 = st.columns(2)
    with col1:
        param1 = st.slider("Parameter 1", 0.0, 1.0, 0.5, 0.01)
    with col2:
        param2 = st.slider("Parameter 2", 0.0, 1.0, 0.5, 0.01)

    # 2. Calculate priors and likelihoods
    priors = {"Hypothesis A": param1, "Hypothesis B": 1 - param1}
    likelihoods = {"Hypothesis A": param2, "Hypothesis B": 1 - param2}

    # 3. Calculate posteriors
    posteriors = calculate_posterior(priors, likelihoods)

    # 4. Display results
    st.subheader("Results")
    results_df = pd.DataFrame({
        "Hypothesis": list(posteriors.keys()),
        "Prior": list(priors.values()),
        "Likelihood": list(likelihoods.values()),
        "Posterior": list(posteriors.values())
    })
    st.dataframe(results_df.style.format({
        "Prior": "{:.3f}",
        "Likelihood": "{:.3f}",
        "Posterior": "{:.3f}"
    }))

    # 5. Visualization
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 6))
    x = range(len(posteriors))
    ax.bar([i - 0.2 for i in x], priors.values(), width=0.4, label="Prior", alpha=0.7)
    ax.bar([i + 0.2 for i in x], posteriors.values(), width=0.4, label="Posterior", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(posteriors.keys())
    ax.set_ylabel("Probability")
    ax.legend()
    st.pyplot(fig)
```

3. **Update app.py:**

```python
# Add import at top
from scenarios.my_new_scenario import render_my_new_scenario

# Update scenario list
scenario = st.sidebar.selectbox(
    "Select Scenario",
    [
        "Medical Test",
        "Weather Prediction",
        "My New Scenario",  # Add here
        # ... other scenarios
    ]
)

# Add dispatch case
elif scenario == "My New Scenario":
    render_my_new_scenario()
```

4. **Test in Streamlit:**

```bash
streamlit run app.py
```

### Adding New Utility Functions

**If adding reusable calculations:**

1. **For general Bayesian functions** → `utils/bayes_utils.py`
2. **For financial/market functions** → `utils/market_utils.py`
3. **For pattern detection** → `utils/pattern_recognition.py`
4. **For entirely new domain** → Create new file `utils/my_domain_utils.py`

**Example - Adding a new Bayesian utility:**

```python
# utils/bayes_utils.py

def calculate_bayes_factor(prior_odds, posterior_odds):
    """
    Calculate Bayes Factor from prior and posterior odds

    Parameters:
    - prior_odds: Prior odds of hypothesis (P(H1)/P(H2))
    - posterior_odds: Posterior odds of hypothesis

    Returns:
    - Bayes Factor (BF)
    """
    return posterior_odds / prior_odds if prior_odds != 0 else None
```

---

## Common Development Tasks

### Task 1: Modifying Existing Scenario

**Example: Add a new parameter to Medical Test scenario**

1. **Read the scenario file:**

```python
# scenarios/medical_test.py
def render_medical_test():
    # Find the parameter section
    sensitivity = st.slider("Test Sensitivity (%)", 0.0, 100.0, 95.0, 0.1) / 100
    # Add your new parameter here
    false_positive_rate = st.slider("False Positive Rate (%)", 0.0, 100.0, 5.0, 0.1) / 100
```

2. **Update calculations to use new parameter**
3. **Update visualizations if needed**
4. **Test thoroughly with various parameter values**

### Task 2: Fixing Bugs

**Systematic debugging approach:**

1. **Identify the error location** (check Streamlit error message)
2. **Check for common issues:**
   - Empty DataFrames (`if data is None or data.empty`)
   - Division by zero
   - Missing dictionary keys
   - Incorrect date formats
   - Type mismatches

3. **Add defensive checks:**

```python
# Before
result = data['Close'].pct_change()

# After (defensive)
if 'Close' not in data.columns:
    st.error("'Close' column not found in data")
    return None
result = data['Close'].pct_change()
```

### Task 3: Adding Visualizations

**Matplotlib (for static plots):**

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(labels, values)
ax.set_xlabel("X Label")
ax.set_ylabel("Y Label")
ax.set_title("Chart Title")
ax.legend()
st.pyplot(fig)
```

**Plotly (for interactive plots):**

```python
import plotly.graph_objects as go

fig = go.Figure()
fig.add_trace(go.Scatter(x=dates, y=values, name="Series 1"))
fig.add_trace(go.Scatter(x=dates, y=values2, name="Series 2"))
fig.update_layout(
    title="Interactive Chart",
    xaxis_title="Date",
    yaxis_title="Value"
)
st.plotly_chart(fig)
```

**Plotly Candlestick (financial charts):**

```python
import plotly.graph_objects as go

fig = go.Figure(data=[go.Candlestick(
    x=data.index,
    open=data['Open'],
    high=data['High'],
    low=data['Low'],
    close=data['Close'],
    name="EURUSD"
)])
fig.update_layout(xaxis_rangeslider_visible=False)
st.plotly_chart(fig, use_container_width=True)
```

### Task 4: Working with Market Data

**Loading CSV data:**

```python
from utils.market_utils import fetch_market_data

# Fetch data from CSV
data = fetch_market_data(
    symbol="EURUSD",
    timeframe="D1",
    start_date="2020-01-01",
    end_date="2024-01-01"
)

# Data structure returned:
# Index: DatetimeIndex
# Columns: Open, High, Low, Close, Volume, Spread, Returns, Log_Returns
```

**Adding technical indicators:**

```python
from utils.market_utils import calculate_rsi, calculate_bollinger_bands

# RSI
rsi = calculate_rsi(data, period=14)
data['RSI'] = rsi

# Bollinger Bands
bb_upper, bb_middle, bb_lower = calculate_bollinger_bands(data, period=20, num_std=2.0)
data['BB_Upper'] = bb_upper
data['BB_Middle'] = bb_middle
data['BB_Lower'] = bb_lower
```

---

## Testing Guidelines

### Current Testing Status

**⚠️ NO FORMAL TEST SUITE EXISTS**

The repository currently has:
- ✅ Manual testing via Streamlit UI
- ❌ No unit tests
- ❌ No integration tests
- ❌ No CI/CD pipeline

### Manual Testing Checklist

When making changes, manually test:

1. **UI Rendering:**
   - [ ] All widgets render correctly
   - [ ] No Streamlit errors in console
   - [ ] Layout looks clean on different screen sizes

2. **Calculations:**
   - [ ] Test with edge cases (0, 1, 0.5 probabilities)
   - [ ] Verify posteriors sum to 1.0
   - [ ] Check for NaN or Inf values

3. **Data Handling:**
   - [ ] Test with empty DataFrames
   - [ ] Test with missing date ranges
   - [ ] Test with insufficient data points

4. **Visualizations:**
   - [ ] Charts display correctly
   - [ ] Axes labels are accurate
   - [ ] Legends match data

### Writing Tests (Future Work)

**If implementing tests, follow this structure:**

```python
# tests/test_bayes_utils.py
import pytest
import numpy as np
from utils.bayes_utils import calculate_posterior

def test_calculate_posterior_basic():
    """Test basic posterior calculation"""
    priors = {"H1": 0.5, "H2": 0.5}
    likelihoods = {"H1": 0.8, "H2": 0.2}

    posteriors = calculate_posterior(priors, likelihoods)

    assert abs(posteriors["H1"] - 0.8) < 0.001
    assert abs(posteriors["H2"] - 0.2) < 0.001
    assert abs(sum(posteriors.values()) - 1.0) < 0.0001

def test_calculate_posterior_sums_to_one():
    """Test that posteriors always sum to 1"""
    priors = {"A": 0.3, "B": 0.5, "C": 0.2}
    likelihoods = {"A": 0.7, "B": 0.2, "C": 0.1}

    posteriors = calculate_posterior(priors, likelihoods)

    assert abs(sum(posteriors.values()) - 1.0) < 0.0001
```

---

## Git Workflow

### Branching Strategy

**Current convention:**

```
Branch pattern: claude/add-[feature-name]-[hash]
Example: claude/add-claude-documentation-vUkdW
```

**Workflow:**

1. **Create feature branch** (if not exists):

```bash
git checkout -b claude/add-my-feature-abc123
```

2. **Make changes and test**

3. **Stage and commit:**

```bash
git add [changed files]
git commit -m "Add feature X to component Y"
```

4. **Push to remote:**

```bash
git push -u origin claude/add-my-feature-abc123
```

### Commit Message Conventions

**Follow these patterns:**

| Pattern | Use Case | Example |
|---------|----------|---------|
| `Add X to Y` | New feature | `Add volatility analysis to financial markets` |
| `Update X in Y` | Enhancement | `Update date handling in financial markets` |
| `Fix X in Y` | Bug fix | `Fix variable reference error in prior calculation` |
| `Refactor X` | Code restructuring | `Refactor custom example to separate module` |
| `fix: X` | Critical bug | `fix: resolve decision boundary visualization error` |

**Good commit messages:**

```bash
✅ Add realized volatility analysis to financial markets page
✅ Fix date handling in financial markets analysis
✅ Refactor medical test scenario to separate module
✅ Update Bayesian calculation to handle edge cases
```

**Bad commit messages:**

```bash
❌ fixed stuff
❌ updates
❌ WIP
❌ asdf
```

### Git Operations with Retries

**Important:** Git push operations should use retry logic:

```bash
# Always use -u flag for new branches
git push -u origin claude/add-my-feature-abc123

# If push fails with network error, retry with exponential backoff:
# - Wait 2s, retry
# - Wait 4s, retry
# - Wait 8s, retry
# - Wait 16s, retry
```

---

## Working with Data Files

### CSV Data Format

**File:** `data/market_data/EURUSD_D1.csv`

```csv
Datetime,Open,High,Low,Close,Volume,Spread
2009-01-01,1.3145,1.3156,1.3048,1.3087,1000000,0.002
2009-01-02,1.3087,1.3234,1.3065,1.3211,1200000,0.0018
...
```

**Loaded as DataFrame:**

```python
data = pd.read_csv('data/market_data/EURUSD_D1.csv', parse_dates=['Datetime'], index_col='Datetime')
# Index: DatetimeIndex
# Columns: Open, High, Low, Close, Volume, Spread
```

### Data Validation

**Always validate data before processing:**

```python
def validate_market_data(data: pd.DataFrame) -> bool:
    """Validate market data structure"""
    required_cols = ['Open', 'High', 'Low', 'Close']

    if data is None or data.empty:
        st.error("Data is empty")
        return False

    if not all(col in data.columns for col in required_cols):
        st.error(f"Missing required columns: {required_cols}")
        return False

    if len(data) < 10:
        st.warning("Insufficient data points (minimum 10 required)")
        return False

    return True
```

---

## Troubleshooting Common Issues

### Issue 1: Streamlit Widget Not Updating

**Symptom:** Widget value changes but UI doesn't update

**Solution:** Check for stale variables in session state

```python
# Bad - uses cached value
value = st.slider("Param", 0, 100, 50)
# ... later code uses old 'value'

# Good - always use fresh widget value
if st.button("Calculate"):
    value = st.slider("Param", 0, 100, 50)  # Get fresh value
    result = calculate(value)
```

### Issue 2: Division by Zero in Calculations

**Symptom:** `ZeroDivisionError` or `inf` values

**Solution:** Add defensive checks

```python
# Bad
std = data['Returns'].std()
zscore = (value - mean) / std  # Error if std = 0

# Good
std = data['Returns'].std()
if std == 0 or np.isnan(std):
    st.warning("Standard deviation is zero, cannot calculate z-score")
    zscore = 0
else:
    zscore = (value - mean) / std
```

### Issue 3: Empty DataFrame After Filtering

**Symptom:** No data displayed after applying filters

**Solution:** Check filter results and provide fallback

```python
filtered_data = data[data['Date'] > start_date]

if filtered_data.empty:
    st.warning(f"No data found after {start_date}. Showing all data.")
    filtered_data = data

st.dataframe(filtered_data)
```

### Issue 4: Memory Issues with Large DataFrames

**Symptom:** Slow performance or crashes with large datasets

**Solution:** Use sampling or rolling windows

```python
# Bad - load entire history
data = fetch_market_data("EURUSD", "D1", "1990-01-01", "2024-01-01")

# Good - limit date range or sample
data = fetch_market_data("EURUSD", "D1", "2020-01-01", "2024-01-01")

# Or sample for visualization
if len(data) > 10000:
    data_sample = data.sample(n=10000, random_state=42)
    st.plotly_chart(create_chart(data_sample))
```

### Issue 5: Pattern Detection Returns No Results

**Symptom:** Pattern detection functions return empty lists

**Solution:** Check threshold parameters and data quality

```python
# Adjust thresholds if no patterns found
patterns = detect_doji(data, threshold=0.1)

if not patterns:
    st.info("No patterns found with current threshold. Try relaxing to 0.15")
    patterns = detect_doji(data, threshold=0.15)

if patterns:
    st.success(f"Found {len(patterns)} patterns")
else:
    st.warning("No patterns detected in this data range")
```

---

## Performance Optimization

### 1. Cache Expensive Calculations

Use Streamlit's caching for expensive operations:

```python
@st.cache_data
def load_market_data(file_path):
    """Load market data with caching"""
    return pd.read_csv(file_path, parse_dates=['Datetime'], index_col='Datetime')

@st.cache_data
def calculate_all_indicators(data):
    """Calculate all technical indicators with caching"""
    data = data.copy()
    data['RSI'] = calculate_rsi(data)
    data['MACD'], data['Signal'], _ = calculate_macd(data)
    return data
```

### 2. Optimize DataFrame Operations

```python
# Bad - multiple iterations
for i in range(len(data)):
    data.loc[i, 'Returns'] = (data.loc[i, 'Close'] - data.loc[i-1, 'Close']) / data.loc[i-1, 'Close']

# Good - vectorized operations
data['Returns'] = data['Close'].pct_change()
```

### 3. Limit Visualization Complexity

```python
# For large datasets, sample before plotting
if len(data) > 5000:
    plot_data = data.iloc[::10]  # Every 10th point
else:
    plot_data = data

fig, ax = plt.subplots()
ax.plot(plot_data.index, plot_data['Close'])
st.pyplot(fig)
```

---

## Development Roadmap

### Completed Features ✅

- [x] Medical Test scenario
- [x] Weather Prediction scenario
- [x] Time Series Analysis (change point detection, forecasting)
- [x] Sensitivity Analysis (parameter, prior, model comparison)
- [x] Financial Markets (technical indicators, patterns, volatility)
- [x] Modular architecture with scenarios and utils
- [x] Candlestick pattern recognition
- [x] Real-time interactive visualizations

### Pending Refactoring ⚠️

- [ ] Move Custom Example to `scenarios/custom_example.py`
- [ ] Move Real World Data (Iris) to `scenarios/real_world_data.py`
- [ ] Move A/B Testing to `scenarios/ab_testing.py`
- [ ] Add comprehensive type hints throughout
- [ ] Add docstrings to all functions
- [ ] Create unit test suite
- [ ] Set up CI/CD pipeline

### Future Features 🔮

- [ ] Bayesian Network visualization
- [ ] Bayesian Decision Theory module
- [ ] Hierarchical Bayesian Models
- [ ] Bayesian Reinforcement Learning (Thompson sampling)
- [ ] Advanced Sensitivity Analysis (Sobol indices, tornado plots)
- [ ] Multi-timeframe market analysis
- [ ] Backtesting capabilities
- [ ] Portfolio optimization

---

## Best Practices for AI Assistants

### DO ✅

1. **Read existing code** before making changes
2. **Follow established patterns** in similar scenarios
3. **Add docstrings** to all new functions
4. **Include type hints** where appropriate
5. **Test manually** with multiple parameter combinations
6. **Check edge cases** (empty data, zero values, None)
7. **Use descriptive variable names** (avoid `x`, `y`, `temp`)
8. **Add comments** for complex Bayesian logic
9. **Validate data** before processing
10. **Provide user-friendly error messages** via `st.error()` or `st.warning()`

### DON'T ❌

1. **Don't guess** - if uncertain, read the existing code first
2. **Don't break existing patterns** - maintain consistency
3. **Don't skip error handling** - always check for None/empty
4. **Don't create duplicate utilities** - check if function exists first
5. **Don't hardcode values** - use Streamlit widgets for parameters
6. **Don't ignore warnings** - they indicate potential issues
7. **Don't push to wrong branch** - verify branch name matches convention
8. **Don't commit without testing** - always test in Streamlit first
9. **Don't add unused dependencies** - check requirements.txt first
10. **Don't remove existing features** without explicit instruction

### Code Review Checklist

Before committing, verify:

- [ ] Code follows naming conventions
- [ ] Functions have docstrings
- [ ] Error handling is present
- [ ] Data validation is implemented
- [ ] Visualizations render correctly
- [ ] No hardcoded paths or values
- [ ] Console shows no errors
- [ ] Commit message follows convention
- [ ] Testing completed with multiple inputs
- [ ] No unused imports

---

## Quick Reference

### Essential Imports

```python
# Core
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Bayesian utilities
from utils.bayes_utils import calculate_posterior, generate_beta_samples, calculate_credible_interval

# Market utilities (if working with financial data)
from utils.market_utils import fetch_market_data, calculate_rsi, calculate_bollinger_bands

# Pattern recognition (if detecting patterns)
from utils.pattern_recognition import detect_doji, detect_hammer, detect_engulfing
```

### Common Streamlit Widgets

```python
# Sliders
value = st.slider("Label", min_value, max_value, default_value, step)

# Number input
number = st.number_input("Label", min_value, max_value, default_value)

# Selectbox
choice = st.selectbox("Label", ["Option 1", "Option 2", "Option 3"])

# Date input
date = st.date_input("Label", default_date)

# Button
if st.button("Click Me"):
    # Action

# Columns
col1, col2, col3 = st.columns(3)
with col1:
    st.write("Column 1")
```

### Common DataFrame Operations

```python
# Calculate returns
data['Returns'] = data['Close'].pct_change()
data['Log_Returns'] = np.log(data['Close'] / data['Close'].shift(1))

# Rolling calculations
data['MA_20'] = data['Close'].rolling(window=20).mean()
data['Volatility'] = data['Returns'].rolling(window=20).std()

# Filter by date
filtered = data[(data.index >= start_date) & (data.index <= end_date)]

# Resample to different frequency
monthly = data.resample('M').last()
```

### Bayes Theorem Reminder

```
P(H|E) = [P(E|H) × P(H)] / P(E)

Where:
- P(H|E) = Posterior probability (what we want)
- P(E|H) = Likelihood (probability of evidence given hypothesis)
- P(H) = Prior probability (initial belief)
- P(E) = Evidence (normalizing constant)
```

---

## Support and Resources

### Documentation

- **Streamlit Docs:** https://docs.streamlit.io/
- **Pandas Docs:** https://pandas.pydata.org/docs/
- **Matplotlib Docs:** https://matplotlib.org/stable/contents.html
- **Plotly Docs:** https://plotly.com/python/

### Internal Documentation

- `README.md` - User-facing setup and features
- `REFACTORING_PLAN.md` - Development roadmap and pending tasks
- `FINANCIAL_MARKETS_PLAN.md` - Financial features planning
- This file (`CLAUDE.md`) - AI assistant guide

### Key Contacts and Resources

For questions or issues:
1. Check existing code in similar scenarios
2. Review utility functions in `utils/`
3. Consult planning documents
4. Test changes manually in Streamlit UI

---

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2026-01-13 | Initial CLAUDE.md creation with comprehensive codebase documentation |

---

**Last Updated:** 2026-01-13
**Repository:** SimpleBayes
**Branch Convention:** `claude/add-[feature]-[hash]`
**Current Status:** Active development, v1.0 with financial markets features
