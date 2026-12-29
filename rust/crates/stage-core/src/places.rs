/// Geographic & weather defaults for every WRCG location folder (ported from `wr_stages.py:PLACES`).
#[derive(Debug, Clone, Copy)]
pub struct PlaceInfo {
    pub lat: f64,
    pub lon: f64,
    pub utc_std: i32,
    pub dst: bool,
    pub month: u32,
    pub day: u32,
    pub weather_row: &'static str,
}

pub const DEFAULT_PLACE: PlaceInfo = PlaceInfo {
    lat: 45.0,
    lon: 5.0,
    utc_std: 1,
    dst: true,
    month: 6,
    day: 15,
    weather_row: "Greece",
};

const PLACES: &[(&[&str], PlaceInfo)] = &[
    (
        &["ES2_SPAIN", "ES_SPAIN"],
        PlaceInfo {
            lat: 41.15,
            lon: 1.05,
            utc_std: 1,
            dst: true,
            month: 10,
            day: 20,
            weather_row: "Greece",
        },
    ),
    (
        &["SSS_ES_MONTJUIC"],
        PlaceInfo {
            lat: 41.36,
            lon: 2.15,
            utc_std: 1,
            dst: true,
            month: 10,
            day: 20,
            weather_row: "Greece",
        },
    ),
    (
        &["MC_MONTECARLO"],
        PlaceInfo {
            lat: 44.55,
            lon: 6.08,
            utc_std: 1,
            dst: false,
            month: 1,
            day: 25,
            weather_row: "MonteCarlo",
        },
    ),
    (
        &["HR_CROATIA"],
        PlaceInfo {
            lat: 45.55,
            lon: 15.55,
            utc_std: 1,
            dst: true,
            month: 4,
            day: 22,
            weather_row: "Alsace",
        },
    ),
    (
        &["JP_JAPAN"],
        PlaceInfo {
            lat: 35.0,
            lon: 137.4,
            utc_std: 9,
            dst: false,
            month: 11,
            day: 16,
            weather_row: "Alsace",
        },
    ),
    (
        &["BE_YPRES"],
        PlaceInfo {
            lat: 50.82,
            lon: 2.85,
            utc_std: 1,
            dst: true,
            month: 8,
            day: 18,
            weather_row: "Wales",
        },
    ),
    (
        &["DE_DEUTSCHLAND"],
        PlaceInfo {
            lat: 49.75,
            lon: 6.75,
            utc_std: 1,
            dst: true,
            month: 8,
            day: 20,
            weather_row: "Alsace",
        },
    ),
    (
        &["SSS_DE_PANZERPLATTE"],
        PlaceInfo {
            lat: 49.53,
            lon: 7.08,
            utc_std: 1,
            dst: true,
            month: 8,
            day: 20,
            weather_row: "Alsace",
        },
    ),
    (
        &["FR_FRANCECORSE"],
        PlaceInfo {
            lat: 41.85,
            lon: 8.85,
            utc_std: 1,
            dst: true,
            month: 4,
            day: 10,
            weather_row: "Greece",
        },
    ),
    (
        &["IT_SANREMO"],
        PlaceInfo {
            lat: 43.85,
            lon: 7.75,
            utc_std: 1,
            dst: true,
            month: 10,
            day: 10,
            weather_row: "Greece",
        },
    ),
    (
        &["GB_WALESGB"],
        PlaceInfo {
            lat: 53.3,
            lon: -3.85,
            utc_std: 0,
            dst: true,
            month: 10,
            day: 4,
            weather_row: "Wales",
        },
    ),
    (
        &["SSS_TK_MARMARIS", "TK_TURKEY"],
        PlaceInfo {
            lat: 36.85,
            lon: 28.27,
            utc_std: 3,
            dst: false,
            month: 9,
            day: 15,
            weather_row: "Greece",
        },
    ),
    (
        &["GR_ACROPOLIS"],
        PlaceInfo {
            lat: 38.5,
            lon: 22.4,
            utc_std: 2,
            dst: true,
            month: 9,
            day: 7,
            weather_row: "Greece",
        },
    ),
    (
        &["MX_MEXICO"],
        PlaceInfo {
            lat: 21.02,
            lon: -101.26,
            utc_std: -6,
            dst: false,
            month: 3,
            day: 16,
            weather_row: "Greece",
        },
    ),
    (
        &["SSS_MX_AUTODROMO_LEON"],
        PlaceInfo {
            lat: 21.1,
            lon: -101.7,
            utc_std: -6,
            dst: false,
            month: 3,
            day: 16,
            weather_row: "Greece",
        },
    ),
    (
        &["PT2_PORTUGAL"],
        PlaceInfo {
            lat: 41.45,
            lon: -8.17,
            utc_std: 0,
            dst: true,
            month: 5,
            day: 12,
            weather_row: "Greece",
        },
    ),
    (
        &["SSS_PT_LOUSADA"],
        PlaceInfo {
            lat: 41.28,
            lon: -8.28,
            utc_std: 0,
            dst: true,
            month: 5,
            day: 12,
            weather_row: "Greece",
        },
    ),
    (
        &["IT_ITALIASARDEGNA", "SSS_IT_ITTIRI"],
        PlaceInfo {
            lat: 40.62,
            lon: 8.54,
            utc_std: 1,
            dst: true,
            month: 6,
            day: 2,
            weather_row: "Greece",
        },
    ),
    (
        &["EE_ESTONIA"],
        PlaceInfo {
            lat: 58.3,
            lon: 26.7,
            utc_std: 2,
            dst: true,
            month: 7,
            day: 16,
            weather_row: "Alsace",
        },
    ),
    (
        &["SSS_EE_TARTU"],
        PlaceInfo {
            lat: 58.38,
            lon: 26.72,
            utc_std: 2,
            dst: true,
            month: 7,
            day: 16,
            weather_row: "Alsace",
        },
    ),
    (
        &["KE_KENYA"],
        PlaceInfo {
            lat: -0.7,
            lon: 36.4,
            utc_std: 3,
            dst: false,
            month: 6,
            day: 23,
            weather_row: "Greece",
        },
    ),
    (
        &["SSS_KE_KASARANI"],
        PlaceInfo {
            lat: -1.22,
            lon: 36.89,
            utc_std: 3,
            dst: false,
            month: 6,
            day: 23,
            weather_row: "Greece",
        },
    ),
    (
        &["FI_FINLAND", "FI2_FINLAND", "SSS_FI_HARJU"],
        PlaceInfo {
            lat: 62.24,
            lon: 25.75,
            utc_std: 2,
            dst: true,
            month: 8,
            day: 2,
            weather_row: "Alsace",
        },
    ),
    (
        &["SE_SWEDEN"],
        PlaceInfo {
            lat: 64.75,
            lon: 20.95,
            utc_std: 1,
            dst: true,
            month: 2,
            day: 15,
            weather_row: "Sweden",
        },
    ),
    (
        &["SE2_SWEDEN"],
        PlaceInfo {
            lat: 63.83,
            lon: 20.26,
            utc_std: 1,
            dst: true,
            month: 2,
            day: 15,
            weather_row: "Sweden",
        },
    ),
    (
        &["NO_NORWAY"],
        PlaceInfo {
            lat: 60.8,
            lon: 11.1,
            utc_std: 1,
            dst: true,
            month: 2,
            day: 20,
            weather_row: "Sweden",
        },
    ),
    (
        &["CL_CHILE"],
        PlaceInfo {
            lat: -36.8,
            lon: -73.05,
            utc_std: -4,
            dst: true,
            month: 9,
            day: 28,
            weather_row: "Wales",
        },
    ),
    (
        &["AR_ARGENTINA", "SSS_AR_FERNET_BRANCA"],
        PlaceInfo {
            lat: -31.4,
            lon: -64.2,
            utc_std: -3,
            dst: false,
            month: 4,
            day: 25,
            weather_row: "Greece",
        },
    ),
    (
        &["NZ_NEWZEALAND", "NZ_NEW_ZEALAND"],
        PlaceInfo {
            lat: -37.8,
            lon: 175.3,
            utc_std: 12,
            dst: true,
            month: 9,
            day: 29,
            weather_row: "Wales",
        },
    ),
];

pub fn place_for_location(location_folder: &str) -> PlaceInfo {
    PLACES
        .iter()
        .find(|(keys, _)| keys.contains(&location_folder))
        .map_or(DEFAULT_PLACE, |(_, info)| *info)
}

/// Canonical English country name for a WRCG location folder (e.g. `"SSS_DE_PANZERPLATTE"` ->
/// `"Germany"`, `"GB_WALESGB"` -> `"United Kingdom"`). Returns `""` for unknown folders.
#[must_use]
pub fn country_for_location(location_folder: &str) -> &'static str {
    match location_folder {
        "ES2_SPAIN" | "ES_SPAIN" | "SSS_ES_MONTJUIC" => "Spain",
        "MC_MONTECARLO" => "Monaco",
        "HR_CROATIA" => "Croatia",
        "JP_JAPAN" => "Japan",
        "BE_YPRES" => "Belgium",
        "DE_DEUTSCHLAND" | "SSS_DE_PANZERPLATTE" => "Germany",
        "FR_FRANCECORSE" => "France",
        "IT_SANREMO" | "IT_ITALIASARDEGNA" | "SSS_IT_ITTIRI" => "Italy",
        "GB_WALESGB" => "United Kingdom",
        "SSS_TK_MARMARIS" | "TK_TURKEY" => "Turkey",
        "GR_ACROPOLIS" => "Greece",
        "MX_MEXICO" | "SSS_MX_AUTODROMO_LEON" => "Mexico",
        "PT2_PORTUGAL" | "SSS_PT_LOUSADA" => "Portugal",
        "EE_ESTONIA" | "SSS_EE_TARTU" => "Estonia",
        "KE_KENYA" | "SSS_KE_KASARANI" => "Kenya",
        "FI_FINLAND" | "FI2_FINLAND" | "SSS_FI_HARJU" => "Finland",
        "SE_SWEDEN" | "SE2_SWEDEN" => "Sweden",
        "NO_NORWAY" => "Norway",
        "CL_CHILE" => "Chile",
        "AR_ARGENTINA" | "SSS_AR_FERNET_BRANCA" => "Argentina",
        "NZ_NEWZEALAND" | "NZ_NEW_ZEALAND" => "New Zealand",
        _ => "",
    }
}

pub fn utc_offset(location_folder: &str, month: u32) -> i32 {
    let p = place_for_location(location_folder);
    if !p.dst {
        return p.utc_std;
    }
    let summer = if p.lat >= 0.0 {
        (4..=10).contains(&month)
    } else {
        month >= 10 || month <= 3
    };
    p.utc_std + i32::from(summer)
}

pub fn country_name(country_en: &str) -> String {
    let base = country_en
        .split(" - ")
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_uppercase();
    let fixed = match base.as_str() {
        "MONTE CARLO" => "MONACO",
        "GREAT BRITAIN" => "UNITED KINGDOM",
        other => other,
    };
    fixed
        .replace('_', " ")
        .split_whitespace()
        .map(|w| {
            let mut chars = w.chars();
            match chars.next() {
                None => String::new(),
                Some(first) => {
                    let mut s = first.to_uppercase().to_string();
                    s.push_str(&chars.as_str().to_lowercase());
                    s
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}
