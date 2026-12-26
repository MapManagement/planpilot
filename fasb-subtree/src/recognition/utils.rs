use std::collections::HashMap;

use pyo3::{PyResult, exceptions::PyRuntimeError, pyfunction};
use savan::nav::facets::Facets;

use crate::{
    cache,
    recognition::metrics::{
        CautiousBasedMetric, MetricType, PlanBasedMetric, RecognitionMetric,
        SignificanceBasedMetric, UniquenessBasedMetric,
    },
    wrappers::wrappers_bindings::PyNavigator,
};

const DEFAULT_PREDICTION_UNCERTAINTY: f32 = 0.05;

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

        let names: Vec<String> = consequences
            .iter()
            .map(|s| s.to_string())
            .filter(|s| s.starts_with("occurs_sometime("))
            .collect();

        hyp.complete_cautious_cons = names;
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

#[pyfunction]
pub fn retrieve_uniqueness_based_metrics(
    nav: &mut PyNavigator,
    route: Vec<String>,
    args: Vec<String>,
) -> PyResult<Vec<UniquenessBasedMetric>> {
    let cautious = retrieve_cautious_based_metrics(nav, route, args)?;

    // Key: landmark; Value: number of hypotheses that share this landmark
    let mut occurrences: HashMap<&str, u32> = HashMap::new();
    for landmark in cautious.iter().flat_map(|m| &m.complete_cautious_cons) {
        *occurrences.entry(landmark.as_str()).or_default() += 1;
    }

    let weight = |landmarks: &[String]| -> f32 {
        landmarks
            .iter()
            .map(|l| 1.0 / occurrences[l.as_str()] as f32)
            .fold(0.0, |total, w| total + w)
    };

    let uniqueness_metric = cautious
        .iter()
        .map(|m| UniquenessBasedMetric {
            hypothesis: m.hypothesis.clone(),
            total_weight: weight(&m.complete_cautious_cons),
            achieved_weight: weight(&m.restricted_cautious_cons),
            reachable: m.reachable,
        })
        .collect();

    Ok(uniqueness_metric)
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
                for metric in retrieve_plan_based_metrics(nav, current_route, args.clone())? {
                    let metric_value = metric.ratio();

                    timeline
                        .entry(metric.hypothesis)
                        .or_default()
                        .push((current_facet.clone(), metric_value));
                }
            }
            MetricType::Cautious => {
                for metric in retrieve_cautious_based_metrics(nav, current_route, args.clone())? {
                    let metric_value = if metric.reachable {
                        metric.ratio()
                    } else {
                        0.0
                    };

                    timeline
                        .entry(metric.hypothesis)
                        .or_default()
                        .push((current_facet.clone(), metric_value));
                }
            }
            MetricType::Uniqueness => {
                for metric in retrieve_uniqueness_based_metrics(nav, current_route, args.clone())? {
                    let metric_value = if metric.reachable {
                        metric.ratio()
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
                for metric in retrieve_significance_based_metrics(nav, current_route)? {
                    let metric_value = metric.ratio();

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
                    if !metric.reachable {
                        continue;
                    }

                    let metric_value = metric.ratio();

                    metrics.insert((metric.hypothesis, *metric_type), metric_value);
                }
            }
            MetricType::Uniqueness => {
                for metric in retrieve_uniqueness_based_metrics(nav, route.clone(), args.clone())? {
                    if !metric.reachable {
                        continue;
                    }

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

    // Get best values per chosen metric type
    for metric_type in metric_types {
        let values = metrics.iter().filter(|((_, m), _)| m == metric_type);
        let best_value = values.clone().map(|(_, v)| *v).fold(0.0_f32, f32::max);

        for (key, value) in values {
            // Leave out hypotheses with zero value score
            if *value > 0.0 && *value >= best_value - uncertainty {
                predicted_goals.insert(key.clone(), *value);
            }
        }
    }

    Ok(predicted_goals)
}
