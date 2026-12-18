from pandas import *


metaData = read_csv('movies_metadata.csv')
print(metaData.head())
print(metaData.info())

creditDat = read_csv('tmdb_5000_credits.csv')
movieDat = read_csv('tmdb_5000_movies.csv')

print(creditDat.info())
print(movieDat.info())