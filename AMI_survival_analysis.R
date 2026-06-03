###############################################
#       Survival Analysis (5-Year Restricted KM)    #
#       --- Optimized for Visualization ---         #
###############################################

library(survival)
library(survminer)
library(tidyverse)

# Define the 5-year cutoff in days
FIVE_YEARS_IN_DAYS <- 5 * 365.25

#=============================
# Load data (Assuming data loading and imputation steps are correct)
#=============================

# NOTE: Replace with your actual path
df <- read.csv('C:/Users/Hp/Desktop/tony_AMI_data/AMI_profile_Survival_analysis_updated_data.csv')

# Subset and create copy
df <- subset(df, all_cause_death_event %in% c(1, 0))
df_1 <- df

# Ensure factor conversion and imputation run here...
# df_1$profile <- as.factor(df_1$profile) 
# ... and other necessary steps for df_1


#====================================================
# Time conversion and restriction (5 years)
#====================================================

df_1$all_cause_death_time_days <- df_1$all_cause_death_time_years * 365.25

df_1 <- df_1 %>%
  mutate(
    time_5yr  = pmin(all_cause_death_time_days, FIVE_YEARS_IN_DAYS),
    event_5yr = ifelse(all_cause_death_time_days <= FIVE_YEARS_IN_DAYS & all_cause_death_event == 1, 1, 0)
  )


#================================================
# 5-Year Kaplan–Meier Survival Model
#================================================

sfit <- survfit(Surv(time_5yr, event_5yr) ~ profile, data = df_1)


#====================================================
# Plot Kaplan–Meier Curve (Matching X-Axis Breaks)
#====================================================

# Define the exact break points (0, 1yr, 2yr, 3yr, 4yr, 5yr)
custom_x_breaks <- c(0, 365, 730, 1095, 1460, 1825)

p <- ggsurvplot(
  sfit,
  conf.int = TRUE,
  pval = TRUE,
  risk.table = TRUE,
  
  # --- Visualization Settings ---
  
  palette = c("darkred", "darkorange", "deeppink"), 
  legend.labs = c("ACUTE-CARD", "CARDIOMIX", "SMO-CARD"),
  legend.title = "Profiles", 
  
  # Axis Labels and Titles
  xlab = "Time (Days)",
  ylab = "Survival Probability",
  
  # 🌟 CRITICAL CHANGE: Use custom breaks for X-axis 🌟
  break.time.by = 365, # Specifies the step size for internal calculation (optional, but good practice)
  xscale = 1, # Ensures the scale is interpreted in days
  
  # Font Sizes 
  font.x = 20,
  font.y = 20,
  font.legend = 18,
  font.tickslab = 18,
  risk.table.fontsize = 6,
  
  ggtheme = theme_minimal() +
    theme(
      panel.grid = element_blank(),
      axis.line = element_line(color = "black")
    )
)

# 🌟 CRITICAL STEP: Manually set the ticks on the ggplot object 🌟
p$plot <- p$plot + 
  ggplot2::scale_x_continuous(breaks = custom_x_breaks) +
  ggplot2::coord_cartesian(ylim = c(0.94, 1.00))

# Also apply the breaks to the risk table
p$table <- p$table + ggplot2::scale_x_continuous(breaks = custom_x_breaks)

# Print the final figure
print(p)










library(survival)
library(pROC) 
library(cmprsk)
library(tidyverse)
library(survminer) # Required for ggsurvplot
library(timeROC)   # Required for time-dependent ROC
library(rms)       # Required for some Cox modeling utilities (though not strictly necessary for coxph)
library(nricens)   # Required for NRI and IDI calculation

# Define the 5-year cutoff in years and days
FIVE_YEARS_IN_YEARS <- 5
FIVE_YEARS_IN_DAYS <- 5 * 365.25 

# Read data 
df <- read.csv('C:/Users/Hp/Desktop/tony_AMI_data/AMI_profile_Survival_analysis_updated_data.csv')

df <- subset(df, all_cause_death_event %in% c(1, 0))

# Create a copy of the dataframe
df_1 <- df

#=============================
# Factor conversion
#=============================

# Ensure all columns used in modeling are correctly factored
df_1 <- df_1 %>%
  mutate(
    sex = as.factor(sex),
    Diabetes = as.factor(Diabetes),
    CAD = as.factor(CAD),
    Cerebrovascular_disease = as.factor(Cerebrovascular_disease),
    Abnormal_aortic_aneurysm = as.factor(Abnormal_aortic_aneurysm),
    PAD = as.factor(PAD),
    profile = as.factor(profile)
  )

#=============================
# Missing value imputation
#=============================

# Function to calculate mode
get_mode <- function(x) {
  unique_x <- unique(x)
  unique_x[which.max(tabulate(match(x, unique_x)))]
}

# Replace missing values
df_1 <- df_1 %>%
  mutate(across(where(is.numeric), ~ifelse(is.na(.), median(., na.rm = TRUE), .))) %>%
  mutate(across(where(is.factor), ~ifelse(is.na(.), get_mode(.), .)))


#====================================================
# Time conversion and restriction (5 years)
#====================================================

# Restrict follow-up to 5 years
df_1 <- df_1 %>%
  mutate(
    # New time variable restricted to 5 years
    time_5yr  = pmin(all_cause_death_time_years, FIVE_YEARS_IN_YEARS),
    # New event variable: event only if death occurred before or at 5 years
    event_5yr = ifelse(all_cause_death_time_years <= FIVE_YEARS_IN_YEARS & all_cause_death_event == 1, 1, 0)
  )

#================================================
# 5-Year Kaplan–Meier Survival Curve Plot
#================================================

# Fit survival model using the restricted time/event variables
sfit <- survfit(Surv(time_5yr, event_5yr) ~ profile, data = df_1)

# Define the custom breaks for 0 to 5 years (0, 1yr, 2yr, 3yr, 4yr, 5yr) in days
custom_x_breaks_days <- c(0, 365, 730, 1095, 1460, 1825)

p <- ggsurvplot(sfit, conf.int=TRUE, pval=TRUE, risk.table=TRUE,
                legend.labs=c("ACUTE-CARD", "CARDIOMIX", "SMO-CARD"), legend.title="Profile",  
                palette=c("darkred", "darkorange", "deeppink"), font.x = 20, 
                font.y = 20, 
                font.legend = 18, 
                font.tickslab = 20,
                risk.table.fontsize = 6, 
                xlab = "Time (Days)",
                ggtheme = theme_minimal() +
                  theme(
                    panel.grid = element_blank(), 
                    axis.line = element_line(color = "black")
                  )
)

# Apply custom breaks (0, 1, 2, 3, 4, 5 years) and Y-axis zoom
p$plot <- p$plot + 
  ggplot2::scale_x_continuous(breaks = custom_x_breaks_days) +
  ggplot2::coord_cartesian(ylim = c(0.90, 1.00))

p$table <- p$table + ggplot2::scale_x_continuous(breaks = custom_x_breaks_days)
print(p)


#================================================
# Cox Proportional Hazards Regression
# (Uses original, unrestricted time: all_cause_death_time_years)
#================================================

# Define predictor columns
biomarkers_1 <- c('profile')
biomarkers_2 <- c('SMART_score')
biomarkers_3 <- c('profile','SMART_score')
biomarkers_4 <- c('profile', 'SMART_score', 'sex', 'Diabetes', 'CAD', 'PAD', 
                  'Cerebrovascular_disease', 'Abnormal_aortic_aneurysm',
                  'age_at_bl', 'IMD_score', 'BMI', 'SBP_bl', 'DBP_bl', 'pulse_rate_bl', 'eGFR')

# Define formulas
formula_1 <- as.formula(paste("Surv(all_cause_death_time_years, all_cause_death_event) ~", paste(c(biomarkers_1), collapse = "+")))
formula_2 <- as.formula(paste("Surv(all_cause_death_time_years, all_cause_death_event) ~", paste(c(biomarkers_2), collapse = "+")))
formula_3 <- as.formula(paste("Surv(all_cause_death_time_years, all_cause_death_event) ~", paste(c(biomarkers_3), collapse = "+")))
formula_4 <- as.formula(paste("Surv(all_cause_death_time_years, all_cause_death_event) ~", paste(c(biomarkers_4), collapse = "+")))

# Fit Cox models
cox_model_profile <- coxph(formula_1, data = df_1)
cox_model_SMART_REACH <- coxph(formula_2, data = df_1)
cox_model_combined <- coxph(formula_3, data = df_1)
cox_model_combined_cova <- coxph(formula_4, data = df_1)

# Summaries (print statements removed for final script format, run summary() to see results)
# summary(cox_model_profile)
# ...


#================================================
# Time-Dependent ROC Analysis (5 Years)
#================================================

df_cleaned <- df_1
surv_data_cleaned <- Surv(time = df_cleaned$all_cause_death_time_years, event = df_cleaned$all_cause_death_event)

# Predict risk scores (linear predictors)
risk_scores_profile <- predict(cox_model_profile, type = "lp")
risk_scores_SMART_REACH <- predict(cox_model_SMART_REACH, type = "lp")
risk_scores_combined <- predict(cox_model_combined, type = "lp")
risk_scores_combined_cova <- predict(cox_model_combined_cova, type = "lp")

# Define the time point for ROC analysis (5 years)
time_5yr_roc <- FIVE_YEARS_IN_YEARS

# Calculate time-dependent ROC curves for each risk score at 5 years
roc_profile_5yr <- timeROC(T=df_cleaned$all_cause_death_time_years, 
                           delta=df_cleaned$all_cause_death_event, 
                           marker=risk_scores_profile, 
                           cause=1, times=time_5yr_roc, iid=TRUE)

roc_risk_SMART_REACH_5yr <- timeROC(T=df_cleaned$all_cause_death_time_years, 
                                    delta=df_cleaned$all_cause_death_event, 
                                    marker=risk_scores_SMART_REACH, 
                                    cause=1, times=time_5yr_roc, iid=TRUE)

roc_combined_5yr <- timeROC(T=df_cleaned$all_cause_death_time_years, 
                            delta=df_cleaned$all_cause_death_event, 
                            marker=risk_scores_combined, 
                            cause=1, times=time_5yr_roc, iid=TRUE)

roc_combined_cova_5yr <- timeROC(T=df_cleaned$all_cause_death_time_years, 
                                 delta=df_cleaned$all_cause_death_event, 
                                 marker=risk_scores_combined_cova, 
                                 cause=1, times=time_5yr_roc, iid=TRUE)


# Extract AUC values at 5 years
auc_profile_5yr <- roc_profile_5yr$AUC[which(roc_profile_5yr$times == time_5yr_roc)]
auc_risk_SMART_REACH_5yr <- roc_risk_SMART_REACH_5yr$AUC[which(roc_risk_SMART_REACH_5yr$times == time_5yr_roc)]
auc_combined_5yr <- roc_combined_5yr$AUC[which(roc_combined_5yr$times == time_5yr_roc)]
auc_combined_cova_5yr <- roc_combined_cova_5yr$AUC[which(roc_combined_cova_5yr$times == time_5yr_roc)]


# Plot ROC curves at 5 years
par(cex.main=1.8, cex.lab=1.8, cex.axis=1.8)
plot(roc_profile_5yr, time=time_5yr_roc, col="green", main="Time-dependent ROC Curves at 5 Years", lwd=2,
     cex.main=3.6, cex.lab=3.6, cex.axis=3.6)
plot(roc_risk_SMART_REACH_5yr, time=time_5yr_roc, add=TRUE, col="blue", lwd=2, cex.main=3.6, cex.lab=3.6, cex.axis=3.6)
plot(roc_combined_5yr, time=time_5yr_roc, add=TRUE, col="darkorange", lwd=2, cex.main=3.6, cex.lab=3.6, cex.axis=3.6)
plot(roc_combined_cova_5yr, time=time_5yr_roc, add=TRUE, col="red", lwd=2, cex.main=3.6, cex.lab=3.6, cex.axis=3.6)
legend("bottomright", legend=c(paste("Model 1 (AUC =", round(auc_profile_5yr, 2), ")"),
                               paste("Model 2 (AUC =", round(auc_risk_SMART_REACH_5yr, 2), ")"),
                               paste("Model 3 (AUC =", round(auc_combined_5yr, 2), ")"),
                               paste("Model 4 (AUC =", round(auc_combined_cova_5yr, 2), ")")),
       col=c("green", "blue", "darkorange", "red"), lwd=2,  cex=1.6)

# Display AUC values
cat("AUC at 5 years:\n")
cat("Profile:", auc_profile_5yr, "\n") 
cat("SMART REACH Scores:", auc_risk_SMART_REACH_5yr, "\n")
cat("Combined:", auc_combined_5yr, "\n")
cat("Combined with Covariates:", auc_combined_cova_5yr, "\n")


#================================================
# NRI and IDI Calculation (5 Years)
#================================================

# Define predictor matrices (Note: factor columns must be encoded if using as.matrix)
z_profile <- model.matrix(~ profile - 1, data = df_cleaned) 
z_SMART_REACH_Scores <- model.matrix(~ profile + SMART_score - 1, data = df_cleaned) 
z_combined <- model.matrix(~ profile + SMART_score - 1, data = df_cleaned) 

# Re-fit Cox models with explicit 'x=TRUE' for nricens
cox_model_profile_nri <- coxph(Surv(all_cause_death_time_years, all_cause_death_event) ~ ., data = data.frame(df_cleaned$all_cause_death_time_years, df_cleaned$all_cause_death_event, z_profile), x = TRUE)
cox_model_SMART_REACH_Scores_nri <- coxph(Surv(all_cause_death_time_years, all_cause_death_event) ~ ., data = data.frame(df_cleaned$all_cause_death_time_years, df_cleaned$all_cause_death_event, z_SMART_REACH_Scores), x = TRUE)
cox_model_combined_nri <- coxph(Surv(all_cause_death_time_years, all_cause_death_event) ~ ., data = data.frame(df_cleaned$all_cause_death_time_years, df_cleaned$all_cause_death_event, z_combined), x = TRUE)


time_horizon_nri <- FIVE_YEARS_IN_YEARS 

# Calculate NRI and IDI for Profiles vs. SMART REACH Scores
nri_idi_profile_vs_SMART_REACH_score <- nricens(
  mdl.std = cox_model_profile_nri,
  mdl.new = cox_model_SMART_REACH_Scores_nri,
  t0 = time_horizon_nri, # 5 years
  cut = c(0.2, 0.4),  
  niter = 10 
)

# Calculate NRI and IDI for Profiles vs. Combined
nri_idi_profile_vs_combined <- nricens(
  mdl.std = cox_model_profile_nri,
  mdl.new = cox_model_combined_nri,
  t0 = time_horizon_nri, # 5 years
  cut = c(0.2, 0.4),
  niter = 10
)

# Calculate NRI and IDI for SMART REACH Scores vs. Combined
nri_idi_risk_SMART_REACH_score <- nricens(
  mdl.std = cox_model_SMART_REACH_Scores_nri,
  mdl.new = cox_model_combined_nri,
  t0 = time_horizon_nri, # 5 years
  cut = c(0.2, 0.4),
  niter = 10
)

# Display NRI/IDI results (run print() to see results)
# print(nri_idi_profile_vs_SMART_REACH_score)
# print(nri_idi_profile_vs_combined)
# print(nri_idi_risk_SMART_REACH_score)