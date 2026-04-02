# =============================================================================
# Robustness: Sun & Abraham + Callaway & Sant'Anna (combined event-study plot)
# =============================================================================
# Reads:  Data/Processed/sdid_pooled_30_tech_2.dta
#         (same dataset as the main adoption spec in 3_b_staggered.do)
# Writes: Output/Appendix/2_robustness_estimators.png
# =============================================================================

# Install packages only if missing (run once)
for (pkg in c("fixest", "haven", "dplyr", "ggplot2", "stringr", "did", "broom")) {
  if (!requireNamespace(pkg, quietly = TRUE)) install.packages(pkg)
}

library(fixest)
library(haven)
library(dplyr)
library(ggplot2)
library(stringr)
library(did)
library(broom)


# === Paths (auto-detect user) ===
user <- Sys.info()["user"]
if (user == "fcanda01") {
    root <- "C:/Users/fcanda01/Desktop/Recherche/Invasive"
} else if (user == "charl") {
    root <- "C:/Users/charl/Documents/Research/Working_paper/invasive_species/invasive-species-ballast-water"
} else {
    stop(paste("Unknown user:", user, "-- add your path to 3_c_staggered_sun.R"))
}
intermediate <- file.path(root, "Data", "Processed")
output_fig   <- file.path(root, "Output", "Appendix")

dir.create(output_fig, showWarnings = FALSE, recursive = TRUE)


# === Data (same pooled 31-country dataset as 7_b) ===
data <- read_dta(file.path(intermediate, "sdid_pooled_30_tech_2.dta"))

data <- data %>%
  mutate(
    first_treat = ifelse(date_switch_year == 0, 10000, date_switch_year)
  )


#########################################
#           Sun & Abraham (2021)        #
#########################################

sa <- feols(
  variable ~ sunab(first_treat, year) | FE_imo + year,
  data = data, vcov = ~FE_flag
)
summary(sa)

# Extract dynamic effects
coefs_sa <- tidy(sa, conf.int = TRUE) %>%
  filter(str_detect(term, "year::")) %>%
  mutate(event_time = as.numeric(str_extract(term, "-?\\d+")),
         method = "Sun & Abraham") %>%
  filter(event_time >= -3, event_time <= 4) %>%
  select(event_time, estimate, conf.low, conf.high, method)

# Add reference period (event_time = -1)
coefs_sa <- bind_rows(
  coefs_sa,
  data.frame(event_time = -1, estimate = 0,
             conf.low = 0, conf.high = 0, method = "Sun & Abraham")
) %>% arrange(event_time)


#########################################
#     Callaway & Sant'Anna (2021)       #
#########################################

cs <- att_gt(
  yname         = "variable",
  tname         = "year",
  idname        = "FE_imo",
  gname         = "date_switch_year",
  control_group = "notyettreated",
  clustervars   = "FE_flag",
  data          = data
)

# Aggregate to dynamic event-study
cs_es <- aggte(cs, type = "dynamic", min_e = -3, max_e = 4)
cs_es

# Extract
cs_df <- data.frame(
  event_time = cs_es$egt,
  estimate   = cs_es$att.egt,
  conf.low   = cs_es$att.egt - 1.96 * cs_es$se.egt,
  conf.high  = cs_es$att.egt + 1.96 * cs_es$se.egt,
  method     = "Callaway & Sant'Anna"
) %>% filter(event_time >= -3, event_time <= 4)

# Add reference period (event_time = -1)
cs_df <- bind_rows(
  cs_df,
  data.frame(event_time = -1, estimate = 0,
             conf.low = 0, conf.high = 0, method = "Callaway & Sant'Anna")
) %>% arrange(event_time)


#########################################
#            Combined plot              #
#########################################

# Stata-style colors
col_sa <- "navy"
col_cs <- "#A0171B"   # Stata cranberry

plot_df <- bind_rows(
  coefs_sa %>% mutate(event_time = event_time - 0.1),
  cs_df    %>% mutate(event_time = event_time + 0.1)
)

p <- ggplot(plot_df, aes(x = event_time, y = estimate,
                         color = method, shape = method)) +
  geom_point(size = 3) +
  geom_errorbar(aes(ymin = conf.low, ymax = conf.high),
                width = 0.15, linewidth = 0.8) +
  geom_hline(yintercept = 0, linewidth = 0.4, color = "black") +
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray60",
             linewidth = 0.6) +
  scale_color_manual(values = c("Sun & Abraham" = col_sa,
                                "Callaway & Sant'Anna" = col_cs)) +
  scale_shape_manual(values = c("Sun & Abraham" = 16,      # filled circle
                                "Callaway & Sant'Anna" = 17)) +  # filled triangle
  scale_x_continuous(breaks = -3:4) +
  labs(
    x     = "Event time",
    y     = "Effect on connection share",
    color = "", shape = ""
  ) +
  theme_minimal(base_size = 14, base_family = "sans") +
  theme(
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    panel.background = element_rect(fill = "white", color = NA),
    plot.background  = element_rect(fill = "white", color = NA),
    legend.position  = "bottom"
  )

p

# Save
out_path <- file.path(output_fig, "2_robustness_estimators.png")
ggsave(
  filename = out_path,
  plot = p,
  width = 8, height = 5, dpi = 300
)

cat("Saved:", out_path, "\n")
if (file.exists(out_path)) cat("File confirmed on disk.\n") else cat("WARNING: file NOT found after ggsave.\n")
