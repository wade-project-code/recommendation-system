# 推薦演算法教學筆記

從基礎概念到實際實作，深入理解推薦演算法的核心知識。

## 目錄

- [什麼是推薦系統？](#什麼是推薦系統)
- [核心概念](#核心概念)
- [主要演算法類型](#主要演算法類型)
- [實作步驟](#實作步驟)
- [實際應用案例](#實際應用案例)
- [進階主題](#進階主題)

## 什麼是推薦系統？

推薦系統是根據用戶歷史行為和偏好，預測並推薦用戶可能感興趣的物品的智能系統。

### 日常生活中的例子
- **Netflix**：根據您觀看的電影推薦相似影片
- **Amazon**：基於購買歷史推薦相關商品  
- **Spotify**：根據聽歌習慣推薦新音樂
- **抖音**：基於互動行為推薦感興趣的影片

## 核心概念

### 基本架構
```
用戶(Users) + 物品(Items) + 互動資料(Interactions) → 推薦結果
```

### 主要挑戰
- **冷啟動問題**：新用戶/新物品缺乏歷史資料
- **資料稀疏性**：大部分用戶只與少數物品互動
- **可擴展性**：如何處理大量用戶和物品
- **多樣性 vs 準確性**：平衡推薦的相關性和多元性

## 主要演算法類型

### 1. 協同過濾 (Collaborative Filtering)

協同過濾基於「相似的用戶喜歡相似的物品」這一假設。

#### 基於用戶的協同過濾

```python
def find_similar_users(target_user, all_users_ratings):
    """尋找與目標用戶相似的其他用戶"""
    similarities = {}
    
    for user, ratings in all_users_ratings.items():
        if user != target_user:
            # 計算餘弦相似度
            similarity = calculate_cosine_similarity(
                all_users_ratings[target_user], 
                ratings
            )
            similarities[user] = similarity
    
    # 返回最相似的5個用戶
    return sorted(similarities.items(), key=lambda x: x[1], reverse=True)[:5]
```

#### 基於物品的協同過濾

```python
def find_similar_items(target_item, user_item_matrix):
    """尋找與目標物品相似的其他物品"""
    similarities = {}
    
    for item in user_item_matrix.columns:
        if item != target_item:
            similarity = calculate_pearson_correlation(
                user_item_matrix[target_item],
                user_item_matrix[item]
            )
            similarities[item] = similarity
    
    return sorted(similarities.items(), key=lambda x: x[1], reverse=True)[:5]
```

### 2. 內容過濾 (Content-Based Filtering)

基於物品特徵和用戶偏好進行推薦。

```python
class ContentBasedRecommender:
    def __init__(self, item_features):
        self.item_features = item_features
        
    def recommend(self, user_history, num_recommendations=5):
        # 建立用戶偏好檔案
        user_profile = self.build_user_profile(user_history)
        
        # 計算物品與用戶偏好的相似度
        recommendations = []
        for item, features in self.item_features.items():
            if item not in user_history:
                similarity = self.calculate_similarity(user_profile, features)
                recommendations.append((item, similarity))
        
        # 返回top-N推薦
        return sorted(recommendations, key=lambda x: x[1], reverse=True)[:num_recommendations]
    
    def build_user_profile(self, user_history):
        """根據用戶歷史物品的特徵建立偏好檔案"""
        profile = {}
        for item in user_history:
            for feature, value in self.item_features[item].items():
                profile[feature] = profile.get(feature, 0) + value
        
        # 正規化
        total = sum(profile.values())
        return {k: v/total for k, v in profile.items()}
```

### 3. 混合推薦 (Hybrid Approaches)

結合多種演算法的優勢。

```python
class HybridRecommender:
    def __init__(self, cf_model, cb_model, cf_weight=0.6, cb_weight=0.4):
        self.cf_model = cf_model
        self.cb_model = cb_model
        self.cf_weight = cf_weight
        self.cb_weight = cb_weight
    
    def recommend(self, user_id, num_recommendations=10):
        # 獲取兩種演算法的推薦結果
        cf_recommendations = self.cf_model.recommend(user_id, num_recommendations)
        cb_recommendations = self.cb_model.recommend(user_id, num_recommendations)
        
        # 合併和加權
        combined_scores = {}
        
        for item, score in cf_recommendations:
            combined_scores[item] = score * self.cf_weight
            
        for item, score in cb_recommendations:
            if item in combined_scores:
                combined_scores[item] += score * self.cb_weight
            else:
                combined_scores[item] = score * self.cb_weight
        
        # 排序並返回結果
        return sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)[:num_recommendations]
```

## 實作步驟

### 步驟1：資料準備

```python
import pandas as pd
import numpy as np

# 範例資料集結構
ratings_data = {
    'user_id': [1, 1, 1, 2, 2, 3, 3, 3],
    'item_id': ['A', 'B', 'C', 'A', 'C', 'B', 'C', 'D'],
    'rating': [5, 3, 4, 4, 5, 2, 5, 4]
}

df = pd.DataFrame(ratings_data)
user_item_matrix = df.pivot(index='user_id', columns='item_id', values='rating').fillna(0)
```

### 步驟2：建立簡單的推薦模型

```python
from sklearn.metrics.pairwise import cosine_similarity

class SimpleCollaborativeFilter:
    def __init__(self, user_item_matrix):
        self.user_item_matrix = user_item_matrix
        self.user_similarity = self.calculate_user_similarity()
    
    def calculate_user_similarity(self):
        return cosine_similarity(self.user_item_matrix)
    
    def recommend_for_user(self, user_id, num_recommendations=3):
        user_index = self.user_item_matrix.index.get_loc(user_id)
        user_similarities = self.user_similarity[user_index]
        
        # 找到相似用戶
        similar_users = np.argsort(user_similarities)[::-1][1:4]  # 除了自己的前3個相似用戶
        
        # 獲取推薦物品
        recommendations = {}
        user_rated_items = self.user_item_matrix.loc[user_id]
        
        for similar_user_index in similar_users:
            similar_user_id = self.user_item_matrix.index[similar_user_index]
            similar_user_ratings = self.user_item_matrix.loc[similar_user_id]
            
            for item, rating in similar_user_ratings.items():
                if rating > 0 and user_rated_items[item] == 0:  # 用戶未評分且相似用戶評分 > 0
                    if item not in recommendations:
                        recommendations[item] = 0
                    recommendations[item] += rating * user_similarities[similar_user_index]
        
        # 排序推薦結果
        sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
        return sorted_recommendations[:num_recommendations]
```

### 步驟3：評估模型效果

```python
def evaluate_recommendations(model, test_data):
    """簡單的評估函數"""
    correct_predictions = 0
    total_predictions = 0
    
    for user_id, actual_items in test_data.items():
        recommended_items = [item for item, score in model.recommend_for_user(user_id, 5)]
        
        for item in recommended_items:
            if item in actual_items:
                correct_predictions += 1
            total_predictions += 1
    
    precision = correct_predictions / total_predictions if total_predictions > 0 else 0
    return precision
```

## 實際應用案例

### 電商推薦系統
- **商品推薦**：基於購買歷史和瀏覽行為
- **交叉銷售**：「經常一起購買的商品」
- **個人化首頁**：根據用戶偏好調整商品展示順序

### 內容推薦平台
- **Netflix**：基於觀看歷史和評分的電影/影集推薦
- **Spotify**：音樂推薦結合聽歌習慣和音樂特徵
- **新聞平台**：根據閱讀習慣推薦相關文章

### 社交媒體
- **Facebook動態牆**：優化內容排序
- **LinkedIn**：職位和人脈推薦
- **Instagram**：探索頁面的個人化內容

## 進階主題

### 深度學習推薦模型
- Neural Collaborative Filtering
- Wide & Deep Learning
- DeepFM

### 實時推薦系統
- 線上學習
- 流式計算
- 快取策略

### 多臂老虎機問題
- 探索 vs 利用平衡
- Upper Confidence Bound
- Thompson Sampling

---

*本教學筆記專注於推薦演算法的核心原理和實作方法，透過理論與程式碼範例的結合，幫助讀者深入理解推薦系統的運作機制。*