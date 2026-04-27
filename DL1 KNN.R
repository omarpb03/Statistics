install.packages("foreign")
install.packages("dplyr")
install.packages("forecast")
install.packages("caret")
install.packages("MLmetrics")
library(MLmetrics)
library("caret")
library(forecast)
library(foreign)
library(dplyr)


data <- read.dta("C:/Users/angve/Downloads/Base_deficit_y_muertos_112017_conesposos.dta")

#Column renaming

new_names <- c(
  "Unique Household identification code (=cunicah)",
  "Clave Unica del Hogar (=unhhid)",
  "Person identification code 2001 (=ps3)",
  "2001 sub-household identifier",
  "Update household code 2003",
  "Person identification code 2003 (=ent2)",
  "2003 sub-household identifier",
  "Person Number/ Numero de Persona",
  "2012 sub-household identifier",
  "2015 sub-household identifier",
  "Elegible for interview in 2012",
  "Follow-up and new sample 2012",
  "Same dwelling in 2012",
  "Locality size 2012",
  "Died between 2003 and 2012",
  "Selected sample for biomarkers 2012",
  "High migration states 2012",
  "Type of non-interview 2012",
  "Type of interview 2012",
  "Order of interview 2012 (in the household)",
  "Interview date 2012",
  "Household weight 2012",
  "Individual weight 2012",
  "Biomarkers weight 2012",
  "Age 2012",
  "Sex 2012 (Male=1)",
  "Elegible para Entrevista en el 2015",
  "Follow-up and new sample/spouses 2015",
  "Same dwelling as in 2012",
  "Locality size 2015",
  "Died between 2012 and 2015",
  "Current Residence in High Migration States from 2012",
  "Type of non-interview 2015",
  "Type of interview 2015",
  "Interview technique - CAPI vs Paper",
  "Interview date 2015",
  "Year of first interview",
  "Year of last interview",
  "Household weight 2015",
  "Individual weight 2015",
  "Age 2015",
  "Sex (Male=1)",
  "Dress","In_out_chair","Walk","Eat","Groom","Toilet","Stairs","Lift",
  "Shop","Meals","Meds","Finance","Lost_weight","Health","H_change","Bed",
  "Tired","Walk_out","Effort","Depressed","No_Happy","Lone","No_Energy",
  "High_BP","Heart_attack","CHF","Stroke","Cancer","Diabetes","Arthritis",
  "CLD","Memory","Grip","Dead","Anorexia","Exercise",
  "Tiempo con cáncer",
  "Versión alterna de c12_12",
  "Frailty index",
  "3 quantiles of frail_index"
)

names(data) <- new_names



#Drop columns with no relevance or not enough information


data_interes <- data[ , c("Locality size 2012",
                          "Died between 2003 and 2012",
                          "High migration states 2012",
                          "Age 2012",
                          "Sex 2012 (Male=1)",
                          "Locality size 2015",
                          "Died between 2012 and 2015",
                          "Current Residence in High Migration States from 2012",
                          "Household weight 2015",
                          "Individual weight 2015",
                          "Dress","In_out_chair","Walk","Eat","Groom","Toilet","Stairs","Lift",
                          "Shop","Meals","Meds","Finance","Lost_weight","Health","H_change","Bed",
                          "Tired","Walk_out","Effort","Depressed","No_Happy","Lone","No_Energy",
                          "High_BP","Heart_attack","CHF","Stroke","Cancer","Diabetes","Arthritis",
                          "CLD","Memory","Grip","Dead","Anorexia","Exercise",
                          "Tiempo con cáncer",
                          "Versión alterna de c12_12",
                          "Frailty index",
                          "3 quantiles of frail_index"
)]


#After renaming and reducing columns drop NA
#data_interes <- na.omit(data_interes)

#Variables as exercise, Dead 2012-2015 ... weren´t considered in the model because all entrys were the same or 1 or 2 exceptions
unique(data$`Dead 2012-2015`)

#Check the data type and recode

#for locality size 2012 recode
data_interes$`Locality size 2012` <- recode(
  data_interes$`Locality size 2012`,
  "1.Population = 100,000+" = "1",
  "2.Population = 15,000 - 99,999" = "2",
  "3.Population = 2,500 - 14,999" = "3",
  "4.Population <2,500" = "4"
)
class(data_interes$`Locality size 2012`)
unique(data_interes$`Locality size 2012`)

# Change to factor 
data_interes$`Locality size 2012` <- factor(
  data_interes$`Locality size 2012`,
  levels = c(1, 2, 3, 4),
  labels = c("Pop100k+", "Pop15k_99k", "Pop2k_14k", "Pop-2500")
)

table(data_interes$`Locality size 2012`, useNA = "ifany")

#Fill the numeric NA´s with column average
data_filled <- data_interes %>%
  mutate(across(where(is.numeric), ~ {
    m <- mean(.x, na.rm = TRUE)
    if (is.nan(m)) .x else ifelse(is.na(.x), m, .x)
  }))


# 1) Dummies + Standarization
dmy <- dummyVars(~ ., data = data_filled, fullRank = TRUE)
data_dummies  <- as.data.frame(predict(dmy, data_filled))

#
df_final <- data_dummies %>%
  mutate(Dead = factor(Dead, levels = c(1,0), labels = c("Dead","Alive")))
#Drop NA
df_final <- df_final[complete.cases(df_final), ]

#Remove columns with almost-zero variance (no information)
zv_global <- sapply(df_final, function(z) length(unique(z)) <= 1)
if (any(zv_global)) df_final <- df_final[, !zv_global, drop = FALSE]


#Separate output ($Dead) 

y <- df_final$Dead
X <- select(df_final, -Dead)

stopifnot(!anyNA(X), !any(is.nan(as.matrix(X))), !any(is.infinite(as.matrix(X))))
stopifnot(nrow(X) == length(y), ncol(X) > 0)
table(y)  # debe haber 2 clases


ctrl <- trainControl(
  method = "repeatedcv",
  number = 5,
  repeats = 2,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)
set.seed(123)

start <- Sys.time()

fit  <- train(
  x = X, y = y, method = "knn",
  preProcess = c("medianImpute", "zv", "center", "scale", "pca"),
  metric = "ROC",
  tuneGrid = data.frame(k= seq(3,21,2)), 
  trControl = ctrl
)

end <- Sys.time()
elapsed <- end - start  # Diferencia
print(elapsed)
fit$results

best_sens <- fit$results$k[ which.max(fit$results$Sens) ]
best_sens

##Precision maxing

ctrl_pr <- trainControl(
  method = "repeatedcv", number = 5, repeats = 2,
  classProbs = TRUE, 
  summaryFunction = prSummary,   # aquí agregas métricas de precision/recall/F
  savePredictions = "final"
)

fit_pr <- train(
  x = X, y = y, method = "knn",
  preProcess = c("medianImpute","zv","center","scale","pca"),
  metric = "Precision",   # ahora caret elegirá el k con mayor Precision
  tuneGrid = data.frame(k = seq(1, 7, 1)),
  trControl = ctrl_pr
)

fit_pr$results     # ver tabla con Precision y Recall por k
fit_pr$bestTune  

sum(data_dummies$Dead, na.rm = TRUE)/14707

