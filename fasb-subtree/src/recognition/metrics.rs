use pyo3::pyclass;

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
pub struct UniquenessBasedMetric {
    pub hypothesis: String,
    pub total_weight: f32,
    pub achieved_weight: f32,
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
    Uniqueness,
}

impl std::str::FromStr for MetricType {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "plan" => Ok(Self::Plan),
            "cautious" => Ok(Self::Cautious),
            "uniqueness" => Ok(Self::Uniqueness),
            "significance" => Ok(Self::Significance),
            _ => Err(format!("unknown metric '{name}'")),
        }
    }
}

impl std::fmt::Display for MetricType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            Self::Plan => "plan",
            Self::Cautious => "cautious",
            Self::Uniqueness => "uniqueness",
            Self::Significance => "significance",
        };
        f.pad(name)
    }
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

impl RecognitionMetric for UniquenessBasedMetric {
    // Ratio of all weighted landmarks of a hypotheses to all weighted landmarks that overlap with
    // the activated facets/observations
    fn ratio(&self) -> f32 {
        if self.total_weight > 0.0 {
            self.achieved_weight / self.total_weight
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
