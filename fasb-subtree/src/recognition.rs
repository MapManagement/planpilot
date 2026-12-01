use std::collections::{HashMap, HashSet};

use pyo3::{PyResult, exceptions::PyRuntimeError, pyfunction};
use savan::nav::facets::Facets;

use crate::wrappers::wrappers_bindings::PyNavigator;

#[pyfunction]
pub fn calculate_plan_based_metric(
    nav: &mut PyNavigator,
    route: Vec<String>,
    args: Vec<String>,
) -> PyResult<()> {
    // Key: hypothesis name; Value: number of plans for that hypothesis
    let mut hypotheses: HashMap<String, i32> = nav
        .nav
        .atoms()
        .filter(|a| a.starts_with("goal_achieved("))
        .map(|hyp| (hyp, 0))
        .collect();

    // Get all possible plans per hypothesis
    for (hyp, total_answer_set_count) in hypotheses.iter_mut() {
        let count = nav
            .nav
            .enumerate_solutions_quietly(None, [hyp.as_str()].into_iter())
            .map_err(|_| PyRuntimeError::new_err("enumerate_solutions_quietly failed"))?;
        *total_answer_set_count = count as i32;
    }

    // Compare total plan count and possible plans under current facets/observation per hypothesis
    for (hyp, total_answer_set_count) in hypotheses.iter_mut() {
        let count = nav
            .nav
            .enumerate_solutions_quietly(
                None,
                route
                    .iter()
                    .chain(args.iter())
                    .chain([hyp])
                    .map(String::as_str),
            )
            .map_err(|_| PyRuntimeError::new_err("enumerate_solutions_quietly failed"))?;
        let restricted_answer_set_count = count as i32;

        println!("Hypothesis: {:}", hyp);
        println!("Non-restrictive solutions: {:}", total_answer_set_count);
        println!("Current solutions: {:}", restricted_answer_set_count);

        if *total_answer_set_count != 0 {
            println!(
                "Ratio: {:.3}\n",
                restricted_answer_set_count as f64 / *total_answer_set_count as f64
            );
        } else {
            println!("Ratio: {:}\n", 0);
        }
    }

    Ok(())
}

#[pyfunction]
pub fn calculate_cautious_based_metric(nav: &mut PyNavigator, route: Vec<String>) -> PyResult<()> {
    // Key: hypothesis name; Value: all cautious consequences for that hypothesis
    let mut hypotheses_cautious: HashMap<String, Vec<String>> = nav
        .nav
        .atoms()
        .filter(|a| a.starts_with("goal_achieved("))
        .map(|hyp| (hyp, vec![]))
        .collect();

    // Get all cautious consequences per hypothesis
    for (hyp, cautious_consequences) in hypotheses_cautious.iter_mut() {
        let consequences = nav
            .nav
            .cautious_consequences([hyp.as_str()].into_iter())
            .ok_or(PyRuntimeError::new_err("cautious_consequences failed"))?;
        let names: Vec<String> = consequences.iter().map(|s| s.to_string()).collect();
        *cautious_consequences = names;
    }

    // Compare cautious consequences and cautious consequences hit by facets/observations per
    // hypothesis
    for (hyp, cautious_consequences) in hypotheses_cautious.iter_mut() {
        println!("Hypothesis: {:}", hyp);
        println!("Route: {:?}", route);
        println!("Cautious: {:?}", cautious_consequences);

        let hash_cautious: HashSet<_> = cautious_consequences.iter().collect();
        let hash_observations: HashSet<_> = route.iter().collect();

        let overlap_count = hash_cautious.intersection(&hash_observations).count();

        println!(
            "Total number of cautious consequences: {:}",
            cautious_consequences.len()
        );
        println!(
            "Cautious consequences hit by observations: {:}",
            overlap_count
        );

        if !cautious_consequences.is_empty() {
            println!(
                "Ratio: {:.3}\n",
                overlap_count as f64 / cautious_consequences.len() as f64
            );
        } else {
            println!("Ratio: {:}\n", 0);
        }
    }

    Ok(())
}
