use std::collections::HashMap;

use pyo3::{PyResult, exceptions::PyRuntimeError, pyclass, pyfunction};
use savan::nav::facets::Facets;

use crate::{cache, wrappers::wrappers_bindings::PyNavigator};

const DEFAULT_PREDICTION_UNCERTAINTY: f32 = 0.05;

pub trait RecognitionMetric {
    fn ratio(&self) -> f32;
}

#[pyclass]
pub struct PlanBasedMetric {
    pub hypothesis: String,
    pub total_number_plan: i32,
    pub restricted_number_plans: i32,
}

#[pyclass]
pub struct CautiousBasedMetric {
    pub hypothesis: String,
    pub complete_cautious_cons: Vec<String>,
    pub restricted_cautious_cons: Vec<String>,
    pub reachable: bool,
}

#[pyclass]
pub struct SignificanceBasedMetric {
    pub hypothesis: String,
    pub complete_facets: Vec<String>,
    pub available_facets: Vec<String>,
}

#[pyclass(from_py_object)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MetricType {
    Plan,
    Cautious,
    Significance,
}

impl RecognitionMetric for PlanBasedMetric {
    fn ratio(&self) -> f32 {
        if self.total_number_plan != 0 {
            self.restricted_number_plans as f32 / self.total_number_plan as f32
        } else {
            0.0
        }
    }
}

impl RecognitionMetric for CautiousBasedMetric {
    fn ratio(&self) -> f32 {
        if !self.complete_cautious_cons.is_empty() {
            self.restricted_cautious_cons.len() as f32 / self.complete_cautious_cons.len() as f32
        } else {
            0.0
        }
    }
}

impl RecognitionMetric for SignificanceBasedMetric {
    fn ratio(&self) -> f32 {
        if !self.complete_facets.is_empty() {
            self.available_facets.len() as f32 / self.complete_facets.len() as f32
        } else {
            0.0
        }
    }
}

#[pyfunction]
pub fn retrieve_plan_based_metrics(
    nav: &mut PyNavigator,
    route: Vec<String>,
    args: Vec<String>,
) -> PyResult<Vec<PlanBasedMetric>> {
    // Key: hypothesis name; Value: number of plans for that hypothesis and restricted number of
    // plans for that hypothesis
    let mut hypotheses: Vec<PlanBasedMetric> = nav
        .nav
        .atoms()
        .filter(|a| a.starts_with("goal_achieved("))
        .map(|hyp| PlanBasedMetric {
            hypothesis: hyp,
            total_number_plan: 0,
            restricted_number_plans: 0,
        })
        .collect();

    // Get all possible plans per hypothesis
    for hyp in hypotheses.iter_mut() {
        let count = nav
            .nav
            .enumerate_solutions_quietly(None, [hyp.hypothesis.as_str()].into_iter())
            .map_err(|_| PyRuntimeError::new_err("enumerate_solutions_quietly failed"))?;
        hyp.total_number_plan = count as i32;
    }

    // Compare total plan count and possible plans under current facets/observation per hypothesis
    for hyp in hypotheses.iter_mut() {
        let count = nav
            .nav
            .enumerate_solutions_quietly(
                None,
                route.iter().chain(args.iter()).chain([&hyp.hypothesis]),
            )
            .map_err(|_| PyRuntimeError::new_err("enumerate_solutions_quietly failed"))?;
        hyp.restricted_number_plans = count as i32;
    }

    Ok(hypotheses)
}

#[pyfunction]
pub fn retrieve_cautious_based_metrics(
    nav: &mut PyNavigator,
    route: Vec<String>,
    args: Vec<String>,
) -> PyResult<Vec<CautiousBasedMetric>> {
    // Key: hypothesis name; Value: all cautious consequences for that hypothesis
    let mut hypotheses: Vec<CautiousBasedMetric> = nav
        .nav
        .atoms()
        .filter(|a| a.starts_with("goal_achieved("))
        .map(|hyp| CautiousBasedMetric {
            hypothesis: hyp,
            complete_cautious_cons: vec![],
            restricted_cautious_cons: vec![],
            reachable: true,
        })
        .collect();

    // Get all cautious consequences per hypothesis
    for hyp in hypotheses.iter_mut() {
        let consequences = nav
            .nav
            .cautious_consequences([hyp.hypothesis.as_str()].into_iter())
            .ok_or(PyRuntimeError::new_err("cautious_consequences failed"))?;

        let unfiltered_names: Vec<String> = consequences.iter().map(|s| s.to_string()).collect();

        println!("Unfiltered: {}", hyp.hypothesis);
        println!("{:?}", unfiltered_names);

        let names: Vec<String> = consequences
            .iter()
            .map(|s| s.to_string())
            .filter(|s| s.starts_with("occurs_sometime("))
            .collect();
        hyp.complete_cautious_cons = names.clone();

        println!("Filtered: {}", hyp.hypothesis);
        println!("{:?}", names);
    }

    // Compare cautious consequences and cautious consequences hit by facets/observations per
    // hypothesis
    for hyp in hypotheses.iter_mut() {
        hyp.restricted_cautious_cons = hyp
            .complete_cautious_cons
            .iter()
            .filter(|c| route.iter().any(|o| as_sometime(o) == **c))
            .cloned()
            .collect();

        let count = nav
            .nav
            .enumerate_solutions_quietly(
                None,
                route.iter().chain(args.iter()).chain([&hyp.hypothesis]),
            )
            .map_err(|_| PyRuntimeError::new_err("enumerate_solutions_quietly failed"))?;

        if count == 0 {
            hyp.reachable = false;
        }
    }

    Ok(hypotheses)
}

// Needed for conversion from occurs(A, T) to occurs_sometime(A)
fn as_sometime(observation: &str) -> String {
    match observation
        .strip_prefix("occurs(")
        .and_then(|rest| rest.rsplit_once(','))
    {
        Some((action, _time)) => format!("occurs_sometime({action})"),
        None => observation.to_string(),
    }
}

#[pyfunction]
pub fn retrieve_significance_based_metrics(
    nav: &mut PyNavigator,
    route: Vec<String>,
) -> PyResult<Vec<SignificanceBasedMetric>> {
    let mut hypotheses: Vec<SignificanceBasedMetric> = nav
        .nav
        .atoms()
        .filter(|a| a.starts_with("goal_achieved("))
        .map(|hyp| SignificanceBasedMetric {
            hypothesis: hyp,
            complete_facets: vec![],
            available_facets: vec![],
        })
        .collect();

    for hyp in hypotheses.iter_mut() {
        let hyp_route: Vec<String> = [hyp.hypothesis.clone()].to_vec();

        // Context: No facets activated for this hypothesis
        hyp.complete_facets = cache::facets(nav, &hyp_route, "facets by route failed")?;

        // Context: Observations / activated facets
        let mut current_hyp_route = route.clone();
        current_hyp_route.push(hyp.hypothesis.to_string());
        hyp.available_facets = cache::facets(nav, &current_hyp_route, "facets by route failed")?;
    }

    Ok(hypotheses)
}

#[pyfunction]
pub fn calculate_full_route(
    nav: &mut PyNavigator,
    route: Vec<String>,
    args: Vec<String>,
    metric_type: MetricType,
) -> PyResult<HashMap<String, Vec<(String, f32)>>> {
    let mut timeline: HashMap<String, Vec<(String, f32)>> = HashMap::new();

    for i in 0..route.len() {
        let current_route = route[..=i].to_vec();
        let current_facet = route[i].clone();

        match metric_type {
            MetricType::Plan => {
                let result = retrieve_plan_based_metrics(nav, current_route, args.clone())?;

                for metric in result {
                    let metric_value = if metric.total_number_plan != 0 {
                        metric.restricted_number_plans as f32 / metric.total_number_plan as f32
                    } else {
                        0.0
                    };

                    timeline
                        .entry(metric.hypothesis)
                        .or_default()
                        .push((current_facet.clone(), metric_value));
                }
            }
            MetricType::Cautious => {
                let result = retrieve_cautious_based_metrics(nav, current_route, args.clone())?;

                for metric in result {
                    let metric_value = if !metric.complete_cautious_cons.is_empty() {
                        metric.restricted_cautious_cons.len() as f32
                            / metric.complete_cautious_cons.len() as f32
                    } else {
                        0.0
                    };

                    timeline
                        .entry(metric.hypothesis)
                        .or_default()
                        .push((current_facet.clone(), metric_value));
                }
            }
            MetricType::Significance => {
                let result = retrieve_significance_based_metrics(nav, current_route)?;

                for metric in result {
                    let metric_value = if !metric.complete_facets.is_empty() {
                        metric.available_facets.len() as f32 / metric.complete_facets.len() as f32
                    } else {
                        0.0
                    };

                    timeline
                        .entry(metric.hypothesis)
                        .or_default()
                        .push((current_facet.clone(), metric_value));
                }
            }
        }
    }

    Ok(timeline)
}

// TODO: How to use multiple metric types for prediction?
pub fn predict_goals(
    nav: &mut PyNavigator,
    route: Vec<String>,
    args: Vec<String>,
    metric_types: &[MetricType],
    uncertainty: Option<f32>,
) -> PyResult<HashMap<(String, MetricType), f32>> {
    let mut metrics: HashMap<(String, MetricType), f32> = HashMap::new();

    // Each calculate_* function already evaluates all hypotheses, each one combined with the
    // route, so call it once per metric type with the plain route.
    for metric_type in metric_types {
        match metric_type {
            MetricType::Plan => {
                for metric in retrieve_plan_based_metrics(nav, route.clone(), args.clone())? {
                    let metric_value = metric.ratio();

                    metrics.insert((metric.hypothesis, *metric_type), metric_value);
                }
            }
            MetricType::Cautious => {
                for metric in retrieve_cautious_based_metrics(nav, route.clone(), args.clone())? {
                    let metric_value = metric.ratio();

                    metrics.insert((metric.hypothesis, *metric_type), metric_value);
                }
            }
            MetricType::Significance => {
                for metric in retrieve_significance_based_metrics(nav, route.clone())? {
                    let metric_value = metric.ratio();

                    metrics.insert((metric.hypothesis, *metric_type), metric_value);
                }
            }
        }
    }

    let uncertainty = uncertainty.unwrap_or(DEFAULT_PREDICTION_UNCERTAINTY);

    let mut predicted_goals: HashMap<(String, MetricType), f32> = HashMap::new();
    let best_value = metrics.values().copied().fold(0.0_f32, f32::max);

    for ((hyp, metric_type), value) in metrics.iter() {
        if *value >= best_value - uncertainty {
            predicted_goals.insert((hyp.clone(), *metric_type), *value);
        }
    }

    Ok(predicted_goals)
}
