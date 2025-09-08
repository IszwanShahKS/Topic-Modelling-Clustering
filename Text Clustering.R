#####################################
########## Part 2: Task 2 ###########
#####################################

################
#1. Load library
################

install.packages("tidytext")
install.packages("dbscan")
install.packages("NbClust")
library(tidytext)
library(tm)
library(textstem)
library(tidyr)
library(ggplot2)
library(dplyr)
library(RColorBrewer)
library(proxy) # clustering algorithm (for cosine distance method)
library(dbscan) # clustering algorithm (for hdbscan)
library(cluster) # To visualize the cluster
library(colorspace) # To create color pallete

###############################
#2. Load dataset from directory
###############################

news <- VCorpus(DirSource("News"))
inspect(news)

##################
#3. Pre-processing
##################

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

##############################
#4. Document Term Matrix (DTM)
##############################

news.dtm <- DocumentTermMatrix(news.6)

###############
#5. TF-IDF ####
###############
# Term Frequency-Inverse Document Frequency (TF-IDF) is a numerical statistic
# demonstrates how important a word is to a corpus.
# ratio number of current word to the number of all words in document/string/etc.

# Present text data numerically, weighted TF-IDF
tdm.tfidf <- weightTfIdf(news.dtm)

tdm.tfidf <- removeSparseTerms(tdm.tfidf, 0.999)
# 0.999 is weightage to remove common/generic words in all documents
# This is necessary because usually terms that high frequency,
# will not give useful information where we might not able to identify the theme of documents 

tfidf.matrix <- as.matrix(tdm.tfidf)

######################################
#6. Find The Best Number of K ####
######################################

#Using elbow plot

# Accumulator for cost results
nk_df <- data.frame()

# Run kmeans for all clusters up to 100
for(i in 1:20){
  #Run kmeans for each level of i, allowing up to 100 iterations for convergence
  kmeans<- kmeans(x = tfidf.matrix,
                  centers = i,
                  iter.max = 100)
  
  #Combine cluster number and cost together, write to df
  nk_df<- rbind(nk_df, cbind(i, kmeans$tot.withinss))
}


names(nk_df) <- c("cluster", "cost")

# Visualize elbow plot
plot(nk_df$cluster, nk_df$cost,
     main = "Elbow Plot",
     pch = 20,
     xlab = "Number of Clusters",
     ylab = "Cost")
lines(nk_df$cluster, nk_df$cost,
      col = "steelblue",
      lwd = 2)
abline(v = 3, col = "red", lty = 2)
# k = 3

############################################
#7. Distance & Clustering Algorithms ####
############################################

# Cosine distance matrix 
dist.matrix <- dist(tfidf.matrix, method = "cosine")

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

# Perform clustering

# K-means clustering
k=3 # Base on elbow plot above
set.seed(123)
clust.kmeans <- kmeans(tfidf.matrix, k)
# 3 clusters (8,33,9)

# Hierarchical clustering
set.seed(123)
clust.hrr <- hclust(dist.matrix, method = "ward.D2")
# 50 objects

# DBSCAN Clustering
set.seed(123)
clust.dbs <- hdbscan(dist.matrix, minPts= 4)
# 0 cluster, 50 noises
# Because there is no density, shape

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

# Visual clustering

#(i) kmeans clustering
# windows(10,10)
clusplot(as.matrix(dist.matrix),
         clust.kmeans$cluster,
         color = T,
         shade = T,
         labels = 2,
         lines = 0,
         main = "Cluster Plot",
         col.txt = "gold2")   # Label text color

#(ii) hierarchical clustering
# windows(10,10)
plot(clust.hrr)
rect.hclust(clust.hrr, 3, border = c("gold2", "green", "orangered"))

#(iii) dbscan clustering
# windows(10,10)
plot(as.matrix(dist.matrix),
     col=clust.dbs$cluster+1L)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

# Combine visual from layout

#(i) Create vector
t.clust.kmeans <- clust.kmeans$cluster
table(t.clust.kmeans)

t.clust.hrr <- cutree(clust.hrr,k = k)
table(t.clust.hrr)

t.clust.dbs <- clust.dbs$cluster
table(t.clust.dbs)

#(ii) Define point
points <- cmdscale(dist.matrix, k = 3)

#(iii) Creating a color palette
palette <- diverge_hcl(k)

#Plot
par(mfrow = c(1,3))
plot(points,
     main = 'K-Means clustering',
     col = as.factor(t.clust.kmeans),
     mai = c(0, 0, 0, 0),
     mar = c(0, 0, 0, 0),
     xaxt = 'n',
     yaxt = 'n',
     xlab = '',
     ylab = '')
plot(points, 
     main = 'Hierarchical clustering',
     col = as.factor(t.clust.hrr),
     mai = c(0, 0, 0, 0),
     mar = c(0, 0, 0, 0),
     xaxt = 'n',
     yaxt = 'n',
     xlab = '',
     ylab = '')
plot(points,
     main = 'Density-based clustering',
     col = as.factor(t.clust.dbs),
     mai = c(0, 0, 0, 0),
     mar = c(0, 0, 0, 0),
     xaxt = 'n',
     yaxt = 'n',
     xlab = '',
     ylab = '')
