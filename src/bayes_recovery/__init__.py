"""Failure recovery for LLM agents via Bayesian tool-status estimation.

The package follows the two stages of the paper:

* Recovery policy construction (``construction``): estimate the Bayes filter parameters
  (``bayes_filter``) and the action completion rates (``completion_rates``) on development data.
* Recovery policy execution (``recovery_policy``): after each tool error, update the belief that
  the fault is transient and execute the candidate call with the larger expected completion rate.
"""

__version__ = "1.0.0"
