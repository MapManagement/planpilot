use std::collections::HashMap;

use pyo3::{FromPyObject, PyResult, exceptions::PyRuntimeError, pyclass, pyfunction};
use savan::nav::facets::Facets;

use crate::{cache, wrappers::wrappers_bindings::PyNavigator};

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

#[pyfunction]
pub fn calculate_plan_based_metric(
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

        println!("Hypothesis: {:}", hyp.hypothesis);
        println!("Non-restrictive solutions: {:}", hyp.total_number_plan);
        println!("Current solutions: {:}", hyp.restricted_number_plans);

        if hyp.total_number_plan != 0 {
            println!(
                "Ratio: {:.3}\n",
                hyp.restricted_number_plans as f64 / hyp.total_number_plan as f64
            );
        } else {
            println!("Ratio: {:.3}\n", 0);
        }
    }

    Ok(hypotheses)
}

#[pyfunction]
pub fn calculate_cautious_based_metric(
    nav: &mut PyNavigator,
    route: Vec<String>,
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
        })
        .collect();

    // Get all cautious consequences per hypothesis
    for hyp in hypotheses.iter_mut() {
        let consequences = nav
            .nav
            .cautious_consequences([hyp.hypothesis.as_str()].into_iter())
            .ok_or(PyRuntimeError::new_err("cautious_consequences failed"))?;
        let names: Vec<String> = consequences.iter().map(|s| s.to_string()).collect();
        hyp.complete_cautious_cons = names;
    }

    // Compare cautious consequences and cautious consequences hit by facets/observations per
    // hypothesis
    for hyp in hypotheses.iter_mut() {
        println!("Hypothesis: {:}", hyp.hypothesis);
        println!("Route: {:?}", route);

        hyp.restricted_cautious_cons = hyp
            .complete_cautious_cons
            .iter()
            .filter(|c| route.contains(c))
            .cloned()
            .collect();

        let overlap_count = hyp.restricted_cautious_cons.len();

        println!(
            "Total number of cautious consequences: {:}",
            hyp.complete_cautious_cons.len()
        );
        println!(
            "Cautious consequences hit by observations: {:}",
            overlap_count
        );

        if !hyp.complete_cautious_cons.is_empty() {
            println!(
                "Ratio: {:.3}\n",
                overlap_count as f64 / hyp.complete_cautious_cons.len() as f64
            );
        } else {
            println!("Ratio: {:.3}\n", 0);
        }
    }

    Ok(hypotheses)
}

#[pyfunction]
pub fn calculate_significance_based_metric(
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
        let total_facet_count = hyp.complete_facets.len() as f32;

        // Context: Observations / activated facets
        let mut current_hyp_route = route.clone();
        current_hyp_route.push(hyp.hypothesis.to_string());
        hyp.available_facets = cache::facets(nav, &current_hyp_route, "facets by route failed")?;
        let current_facet_count = hyp.available_facets.len() as f32;

        println!("Hypothesis: {:}", hyp.hypothesis);
        println!("Total number of facets: {:}", total_facet_count);
        println!(
            "Current number of facets (possibly reduced by observations): {:}",
            current_facet_count
        );

        if total_facet_count == 0.0 {
            println!("Ratio: {:.3}", 0);
        } else {
            println!("Ratio: {:.3}", current_facet_count / total_facet_count);
        }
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
                let result = calculate_plan_based_metric(nav, current_route, args.clone())?;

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
                let result = calculate_cautious_based_metric(nav, current_route)?;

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
                let result = calculate_significance_based_metric(nav, current_route)?;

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

pub fn predict_goals(
    nav: &mut PyNavigator,
    route: Vec<String>,
    args: Vec<String>,
    metric_types: &[MetricType],
) -> PyResult<HashMap<(String, MetricType), f32>> {
    let mut metrics: HashMap<(String, MetricType), f32> = HashMap::new();
    let hypotheses: Vec<String> = nav
        .nav
        .atoms()
        .filter(|a| a.starts_with("goal_achieved("))
        .collect();

    for metric_type in metric_types {
        for hyp in hypotheses.iter() {
            let hyp_route: Vec<String> = route.iter().cloned().chain([hyp.clone()]).collect();
            let mut metric_value = 0.0;

            match metric_type {
                MetricType::Plan => {
                    let result = calculate_plan_based_metric(nav, hyp_route, args.clone())?;

                    for metric in result {
                        metric_value = if metric.total_number_plan != 0 {
                            metric.restricted_number_plans as f32 / metric.total_number_plan as f32
                        } else {
                            0.0
                        };
                    }
                }
                MetricType::Cautious => {
                    let result = calculate_cautious_based_metric(nav, hyp_route)?;

                    for metric in result {
                        metric_value = if !metric.complete_cautious_cons.is_empty() {
                            metric.restricted_cautious_cons.len() as f32
                                / metric.complete_cautious_cons.len() as f32
                        } else {
                            0.0
                        };
                    }
                }
                MetricType::Significance => {
                    let result = calculate_significance_based_metric(nav, hyp_route)?;

                    for metric in result {
                        metric_value = if !metric.complete_facets.is_empty() {
                            metric.available_facets.len() as f32
                                / metric.complete_facets.len() as f32
                        } else {
                            0.0
                        };
                    }
                }
            }

            metrics.insert((hyp.to_string(), metric_type.clone()), metric_value);
        }
    }

    Ok(metrics)
}
