#####################################
########## Part 2: Task 1 ###########
#####################################

#####======#####
#1. Load library
#####======#####

install.packages("tidytext")
install.packages("topicmodels")
install.packages("proxy")
install.packages("reshape")
library(tidytext)
library(topicmodels)
library(tm)
library(textstem)
library(tidyr)
library(ggplot2)
library(dplyr)
library(proxy)
library(reshape2)
library(RColorBrewer)

#####=====================#####
#2. Load dataset from directory
#####=====================#####

news <- VCorpus(DirSource("News"))
inspect(news)

#####=========####
#3. Pre-processing
#####=========####

#(i) Change to lower case

news.1 <- tm_map(news, content_transformer(tolower))
inspect(news.1)
sapply(news.1, as.character)

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#(ii) Change any character into space

toSpace <- content_transformer(function(x, pattern){
  return(gsub(pattern, " ", x))
})

# Remove hyphen (-)

news.2 <- tm_map(news.1, toSpace, "-")
inspect(news.2)
sapply(news.2, as.character)

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#(iii) Remove numbers

news.3 <- tm_map(news.2, removeNumbers)
inspect(news.3)
sapply(news.3, as.character)

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#(iv) Remove punctuation

news.4 <- tm_map(news.3, removePunctuation)
inspect(news.4)
sapply(news.4, as.character)

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#(v) Remove stopwords

news.5 <- tm_map(news.4, removeWords, stopwords("en"))
inspect(news.5)
sapply(news.5, as.character)

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#(vi) Remove whitespace

news.6 <- tm_map(news.5, stripWhitespace)
inspect(news.6)
sapply(news.6, as.character)

#####========####
#4. Lemmatization
#####========####

news.lemm <- tm_map(news.6, content_transformer(lemmatize_strings))
inspect(news.lemm)
sapply(news.lemm, as.character)

#####=====================####
#5. Document Term Matrix (DTM)
#####=====================####

#(i) Term Document Matrix

news.dtm <- DocumentTermMatrix(news.lemm)

#####==================================================####
#6. Topic Modelling Using Latent Dirichlet Allocation (LDA)
#####==================================================####
####================ No. of topic = 3 =================####
#####==================================================####

#6(i) Create 3 topics 

news.3k.lda <- LDA(news.dtm, k=3, control=list(seed=1234))

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#6(ii) Extract the per-topic-per-word-probabilities

news.3topics<-tidy(news.3k.lda, matrix="beta")

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#6(iii) Find 8 terms that are most common within each topic

news.3k.top8terms <- news.3topics %>%
  group_by(topic) %>% 
  top_n(8,beta) %>% 
  ungroup () %>% 
  arrange (topic, -beta)

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#6(iv) Visualize the top 8 terms separate by topic

news.3k.top8terms %>% mutate(term = reorder(term, beta)) %>%
  ggplot(aes (term, beta, fill=factor(topic))) +
  geom_col(show.legend = FALSE) +
  facet_wrap(~topic, scales = "free") +
  scale_fill_manual(values = c("indianred", "tomato1", "brown")) +
  labs(
    title = "Terms Associated With Topic",
    x = "Terms",
    y = "Beta") +
  coord_flip() +
  theme_minimal()

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#6(v) Beta Spread - To clearly see what terms associated with the topic

#6(v)(a) Topic 1 vs Topic 2

beta.spread.3k.12 <- news.3topics %>%
  mutate (topic = paste0("topic", topic)) %>%
  spread(topic, beta) %>%
  filter (topic1 > 0.005 | topic2 > 0.005) %>% 
  mutate(log_ratio = log2(topic2 / topic1))

# Visual

beta.spread.3k.12 %>%
  mutate(term = reorder(term, log_ratio)) %>%
  ggplot(aes (term, log_ratio)) +
  geom_col(fill = "indianred", show.legend = FALSE) +
  labs(title = "Topic 1 vs Topic 2",
       x = "Term",
       y = "Log Ratio") +
  coord_flip() +
  theme_minimal()
  
#xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx#

#6(v)(b) Topic 1 vs Topic 3

beta.spread.3k.13 <- news.3topics %>%
  mutate (topic = paste0("topic", topic)) %>%
  spread(topic, beta) %>%
  filter (topic1 > 0.005 | topic3 > 0.005) %>% 
  mutate(log_ratio = log2(topic3 / topic1))

# Visual

beta.spread.3k.13 %>%
  mutate(term = reorder(term, log_ratio)) %>%
  ggplot(aes (term, log_ratio)) +
  geom_col(fill = "tomato1", show.legend = FALSE) +
  labs(title = "Topic 1 vs Topic 3",
       x = "Term",
       y = "Log Ratio") +
  coord_flip() +
  theme_minimal()

#xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx#

#6(v)(c) Topic 2 vs Topic 3

beta.spread.3k.23 <- news.3topics %>%
  mutate (topic = paste0("topic", topic)) %>%
  spread(topic, beta) %>%
  filter (topic2 > 0.005 | topic3 > 0.005) %>% 
  mutate(log_ratio = log2(topic3 / topic2))

# Visual

beta.spread.3k.23 %>%
  mutate(term = reorder(term, log_ratio)) %>%
  ggplot(aes (term, log_ratio)) +
  geom_col(fill = "brown", show.legend = FALSE) +
  labs(title = "Topic 2 vs Topic 3",
       x = "Term",
       y = "Log Ratio") +
  coord_flip() +
  theme_minimal()

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#6(vi) Extract the per-document-per-topic-probabilities

news.3docs <- tidy(news.3k.lda, matrix="gamma")

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#6(vii) Analysis 1: Identify topic distribution for each document

#6(vii)(a) Find gamma by topic for each document

nd.topic1 <- news.3docs %>%
  filter(topic==1) %>%
  arrange(-gamma) %>%
  as.data.frame()

nd.topic2 <- news.3docs %>%
  filter(topic==2) %>%
  arrange(-gamma) %>%
  as.data.frame()

nd.topic3 <- news.3docs %>%
  filter(topic==3) %>%
  arrange(-gamma) %>%
  as.data.frame()

#6(vii)(b) Merge data set

c1 <- as.data.frame(full_join(nd.topic1, nd.topic2, by = "document"))
c1 <- as.data.frame(full_join(c1, nd.topic3, by = "document"))

#6(vii)(c) Rename column & maintain specific column

c1 <- c1 %>%
  rename(
    gamma.topic1 = gamma.x,
    gamma.topic2 = gamma.y,
    gamma.topic3 = gamma
  )

c1 <- c1[c(1,3,5,7)]

#6(vii)(d) Identify where each document belongs based on their highest gamma

c1$topic <- apply(c1[, c("gamma.topic1", "gamma.topic2", "gamma.topic3")], 1, function(x) {
  which.max(x)
})

table(c1$topic)

#6(vii)(d) Visual

c1 %>%
  ggplot(aes(x = as.factor(topic), fill = as.factor(topic))) +
  geom_bar() +
  labs(
    title = "Distribution of Document by Topic",
    x = "Topic",
    y = "Number of Documents",
    fill = "Topic") +
  scale_fill_manual(values = c("indianred", "tomato1", "brown")) +
  theme_minimal()

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#6(viii) Analysis 2: Topic Similarity Matrix
# Identify how similar/distinct one topic to another topics
# Using Jensen-Shannon Divergence, which 
# measuring the similarity between two probability distributions
# 0 = identical, higher = more different

#6(viii)(a) Get the per-topic-per-word probability matrix (beta)

beta_matrix.3k <- as.matrix(posterior( news.3k.lda)$terms)

#6(viii)(b) Define Jensen-Shannon Divergence Function

js_divergence <- function(p, q, eps = 1e-12) {
  p <- p + eps
  q <- q + eps
  m <- 0.5 * (p + q)
  return(0.5 * sum(p * log(p / m)) + 0.5 * sum(q * log(q / m)))
}


#6(viii)(c) Compute pairwise Jensen-Shannon Divergence

k <- nrow(beta_matrix.3k)
js_matrix <- matrix(0, nrow = k, ncol = k)

for (i in 1:k) {
  for (j in 1:k) {
    js_matrix[i, j] <- js_divergence(beta_matrix.3k[i, ], beta_matrix.3k[j, ])
  }
}

# Set row and column names

topic_labels <- paste("Topic", 1:k)
rownames(js_matrix) <- topic_labels
colnames(js_matrix) <- topic_labels

#6(viii)(d) Visualise

# Convert to long format

js3k_long <- melt(js_matrix, varnames = c("Topic1", "Topic2"), value.name = "Divergence")

# Ensure factor ordering is preserved

js3k_long$Topic1 <- factor(js3k_long$Topic1, levels = topic_labels)
js3k_long$Topic2 <- factor(js3k_long$Topic2, levels = topic_labels)

# Plot heatmap

ggplot(js3k_long, aes(x = Topic1, y = Topic2, fill = Divergence)) +
  geom_tile() +
  geom_text(aes(label = round(Divergence, 3)), size = 4, color = "pink") +
  scale_fill_gradientn(
    colors = brewer.pal(9, "Reds"), 
    name = "JS Divergence") +
  theme_minimal() +
  labs( title = "Heatmap: Topic Similarity Matrix", x = "Topic", y = "Topic") +
  coord_fixed()


#####==================================================####
#7. Topic Modelling Using Latent Dirichlet Allocation (LDA)
#####==================================================####
####================ No. of topic = 6 =================####
#####==================================================####

#7(i) Create 6 topics 

news.6k.lda <- LDA(news.dtm, k=6, control=list(seed=1234))

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#7(ii) Extract the per-topic-per-word-probabilities

news.6topics<-tidy(news.6k.lda, matrix="beta")

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#7(iii) Find 8 terms that are most common within each topic

news.6k.top8terms <- news.6topics %>%
  group_by(topic) %>% 
  top_n(8,beta) %>% 
  ungroup () %>% 
  arrange (topic, -beta)

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#7(iv) Visualize the top 8 terms separate by topic

news.6k.top8terms %>% mutate(term = reorder(term, beta)) %>%
  ggplot(aes (term, beta, fill=factor(topic))) +
  geom_col(show.legend = FALSE) +
  facet_wrap(~topic, scales = "free") +
  scale_fill_manual(values = c("bisque", "pink", "lightsalmon1",
                              "indianred", "tomato1", "brown")) +
  labs(
    title = "Terms Associated With Topic",
    x = "Terms",
    y = "Beta") +
  coord_flip() +
  theme_minimal()


#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#7(v) Beta Spread - To clearly see what terms associated with the topic

#7(v)(a) Topic 1 vs Topic 2

beta.spread.6k.12 <- news.6topics %>%
  mutate (topic = paste0("topic", topic)) %>%
  spread(topic, beta) %>%
  filter (topic1 > 0.005 | topic2 > 0.005) %>% 
  mutate(log_ratio = log2(topic2 / topic1))

# Visual

beta.spread.6k.12 %>%
  mutate(term = reorder(term, log_ratio)) %>%
  ggplot(aes (term, log_ratio)) +
  geom_col(fill = "brown", show.legend = FALSE) +
  labs(title = "Topic 1 vs Topic 2",
       x = "Term",
       y = "Log Ratio") +
  coord_flip()+
  theme_minimal()

#xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx#

#7(v)(b) Topic 3 vs Topic 4

beta.spread.6k.34 <- news.6topics %>%
  mutate (topic = paste0("topic", topic)) %>%
  spread(topic, beta) %>%
  filter (topic3 > 0.005 | topic4 > 0.005) %>% 
  mutate(log_ratio = log2(topic4 / topic3))

# Visual

beta.spread.6k.34 %>%
  mutate(term = reorder(term, log_ratio)) %>%
  ggplot(aes (term, log_ratio)) +
  geom_col(fill = "tomato1", show.legend = FALSE) +
  labs(title = "Topic 3 vs Topic 4",
       x = "Term",
       y = "Log Ratio") +
  coord_flip()+
  theme_minimal()

#xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx#

#7(v)(c) Topic 5 vs Topic 6

beta.spread.6k.56 <- news.6topics %>%
  mutate (topic = paste0("topic", topic)) %>%
  spread(topic, beta) %>%
  filter (topic5 > 0.005 | topic6 > 0.005) %>% 
  mutate(log_ratio = log2(topic6 / topic5))

# Visual

beta.spread.6k.56 %>%
  mutate(term = reorder(term, log_ratio)) %>%
  ggplot(aes (term, log_ratio)) +
  geom_col(fill = "indianred", show.legend = FALSE) +
  labs(title = "Topic 5 vs Topic 6",
       x = "Term",
       y = "Log Ratio") +
  coord_flip()+
  theme_minimal()

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#7(vi) Extract the per-document-per-topic-probabilities

news.6docs <- tidy(news.6k.lda, matrix="gamma")

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#7(vii) Analysis 1: Identify topic distribution for each document

#7(vii)(a) Find gamma by topic for each document

nd.topic1.6 <- news.6docs %>%
  filter(topic==1) %>%
  arrange(-gamma) %>%
  as.data.frame()

nd.topic2.6 <- news.6docs %>%
  filter(topic==2) %>%
  arrange(-gamma) %>%
  as.data.frame()

nd.topic3.6 <- news.6docs %>%
  filter(topic==3) %>%
  arrange(-gamma) %>%
  as.data.frame()

nd.topic4.6 <- news.6docs %>%
  filter(topic==4) %>%
  arrange(-gamma) %>%
  as.data.frame()

nd.topic5.6 <- news.6docs %>%
  filter(topic==5) %>%
  arrange(-gamma) %>%
  as.data.frame()

nd.topic6.6 <- news.6docs %>%
  filter(topic==6) %>%
  arrange(-gamma) %>%
  as.data.frame()

#7(vii)(b) Merge data set

c2 <- as.data.frame(full_join(nd.topic1.6, nd.topic2.6, by = "document"))
c2 <- as.data.frame(full_join(c2, nd.topic3.6, by = "document"))
c2 <- as.data.frame(full_join(c2, nd.topic4.6, by = "document"))
c2 <- as.data.frame(full_join(c2, nd.topic5.6, by = "document"))
c2 <- as.data.frame(full_join(c2, nd.topic6.6, by = "document"))

#7(vii)(c) Rename column & maintain specific column

c2 <- c2 %>%
  rename(
    gamma.topic1 = gamma.x,
    gamma.topic2 = gamma.y,
    gamma.topic3 = gamma.x.x,
    gamma.topic4 = gamma.y.y,
    gamma.topic5 = gamma.x.x.x,
    gamma.topic6 = gamma.y.y.y
  )

c2 <- c2[c(1,3,5,7,9,11,13)]

#7(vii)(d) Identify where each document belongs based on their highest gamma

c2$topic <- apply(c2[, c("gamma.topic1", "gamma.topic2", "gamma.topic3",
                         "gamma.topic4", "gamma.topic5", "gamma.topic6")],
                  1,
                  function(x) { which.max(x)})

table(c2$topic)

#7(vii)(d) Visual

c2 %>%
  ggplot(aes(x = as.factor(topic), fill = as.factor(topic))) +
  geom_bar() +
  labs(
    title = "Distribution of Document by Topic",
    x = "Topic",
    y = "Number of Documents",
    fill = "Topic") +
  scale_fill_manual(values = c("bisque", "pink", "lightsalmon1",
                               "indianred", "tomato1", "brown")) +
  theme_minimal()

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#

#7(viii) Analysis 2: Topic Similarity Matrix
# Identify how similar/distinct one topic to another topics
# Using Jensen-Shannon Divergence, which 
# measuring the similarity between two probability distributions
# 0 = identical, higher = more different

#7(viii)(a) Get the per-topic-per-word probability matrix (beta)

beta_matrix.6k <- as.matrix(posterior( news.6k.lda)$terms)

#7(viii)(b) Define Jensen-Shannon Divergence Function

js_divergence <- function(p, q, eps = 1e-12) {
  p <- p + eps
  q <- q + eps
  m <- 0.5 * (p + q)
  return(0.5 * sum(p * log(p / m)) + 0.5 * sum(q * log(q / m)))
}

#7(viii)(c) Compute pairwise Jensen-Shannon Divergence

k <- nrow(beta_matrix.6k)
js_matrix <- matrix(0, nrow = k, ncol = k)

for (i in 1:k) {
  for (j in 1:k) {
    js_matrix[i, j] <- js_divergence(beta_matrix.6k[i, ], beta_matrix.6k[j, ])
  }
}

# Set row and column names

topic_labels <- paste("Topic", 1:k)
rownames(js_matrix) <- topic_labels
colnames(js_matrix) <- topic_labels

#6(viii)(d) Visualise

# Convert to long format

js6k_long <- melt(js_matrix, varnames = c("Topic1", "Topic2"), value.name = "Divergence")

# Ensure factor ordering is preserved

js6k_long$Topic1 <- factor(js6k_long$Topic1, levels = topic_labels)
js6k_long$Topic2 <- factor(js6k_long$Topic2, levels = topic_labels)

# Plot heatmap

ggplot(js6k_long, aes(x = Topic1, y = Topic2, fill = Divergence)) +
  geom_tile() +
  geom_text(aes(label = round(Divergence, 3)), size = 4, color = "pink") +
  scale_fill_gradientn(
    colors = brewer.pal(9, "Reds"), 
    name = "JS Divergence") +
  theme_minimal() +
  labs( title = "Heatmap: Topic Similarity Matrix", x = "Topic", y = "Topic") +
  coord_fixed()

