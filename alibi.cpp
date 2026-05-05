/******************************************************************************

Welcome to GDB Online.
  GDB online is an online compiler and debugger tool for C, C++, Python, PHP, Ruby, 
  C#, OCaml, VB, Perl, Swift, Prolog, Javascript, Pascal, COBOL, HTML, CSS, JS
  Code, Compile, Run and Debug online from anywhere in world.

*******************************************************************************/
#include <stdio.h>
#include <iostream>
#include <vector>
#include <cmath>

#include <vector>

std::vector<std::vector<std::vector<float>>> alibi_bias(
    int heads,
    int seq,
    const std::vector<float>& slopes,
    const std::vector<std::vector<float>>& rel_pos
) {
    std::vector<std::vector<std::vector<float>>> result(
        heads,
        std::vector<std::vector<float>>(seq, std::vector<float>(seq))
    );

    for (int h = 0; h < heads; h++) {
        for (int i = 0; i < seq; i++) {
            for (int j = 0; j < seq; j++) {
                result[h][i][j] = slopes[h] * rel_pos[i][j];
            }
        }
    }

    return result;
}

std::vector<std::vector<std::vector<float>>> matmul(std::vector<std::vector<std::vector<float>>>& A, std::vector<std::vector<float>>& B){
    int batch = A.size();
    int seq = A[0].size();
    int int_dim = A[0][0].size();
    int out_dim = B[0].size();
    
    std::vector<std::vector<std::vector<float>>> result(batch, std::vector<std::vector<float>>(seq, std::vector<float>(out_dim, 0.0f)));
    
    for (int b = 0; b < batch; b++) {
        for (int i = 0; i < seq; i++) {
            for (int j = 0; j < out_dim; j++) {
                for (int k = 0; k < int_dim; k++) {
                    result[b][i][j] += A[b][i][k] * B[k][j];
                }
            }
        }
    }
    return result;
    
}

auto reshape_heads(std::vector<std::vector<std::vector<float>>>& X, int batch, int seq, int n_heads, int d_head){
    std::vector<std::vector<std::vector<std::vector<float>>>> out(batch, std::vector<std::vector<std::vector<float>>>(n_heads, std::vector<std::vector<float>>(seq, std::vector<float>(d_head))));
    for(int b = 0; b<batch; b++){
        for(int s = 0; s<seq; s++){
            for(int h = 0; h<n_heads; h++){
                for(int d = 0; d<d_head; d++){
                    out[b][h][s][d] = X[b][s][h*d_head + d];
                }
            }
        }
    }
    
    return out;
}

auto compute_attention_scores( std::vector<std::vector<std::vector<std::vector<float>>>>& Q, std::vector<std::vector<std::vector<std::vector<float>>>>& K, int batch, int heads, int seq, int d_head){
    std::vector<std::vector<std::vector<std::vector<float>>>> scores(batch, std::vector<std::vector<std::vector<float>>>( heads,std::vector<std::vector<float>>(seq, std::vector<float>(seq, 0.0f))));
    
    float scale = 1.0f / std::sqrt(d_head);
    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < heads; h++) {
            for (int i = 0; i < seq; i++) {
                for (int j = 0; j < seq; j++) {
                    float dot = 0.0f;
                    for (int d = 0; d < d_head; d++) {
                        dot += Q[b][h][i][d] * K[b][h][j][d];
                    }
                    scores[b][h][i][j] = dot * scale;
                }
            }
        }
    }

    return scores;
    
    
}

std::vector<float> get_power_of_2_slopes(int n){
    std::vector<float> slopes;
    
    float start = std::pow(2.0f, -std::pow(2.0f, -(std::log2(n) - 3)));
    float ratio = start;
   
    for(int i =0; i<n; i++){
        float calc_val = start* std::pow(ratio, i);
        slopes.push_back(calc_val);
    }
    
    return slopes;
}

std::vector<float> get_slopes(int n_heads){
    if(std::floor(std::log2(n_heads)) == std::log2(n_heads)){
        return get_power_of_2_slopes(n_heads);
    }
    else{
        int closest_power = std::pow(2, std::floor(std::log2(n_heads)));
        std::vector<float> slopes = get_power_of_2_slopes(closest_power);
        std::vector<float> extra = get_slopes(2*closest_power);
        std::vector<float> selected;
        
        for(int i =0; i<extra.size(); i+=2){
            selected.push_back(extra[i]);
        }
        
        int needed = n_heads - closest_power;
        for(int i = 0; i<needed; i++){
            slopes.push_back(selected[i]);
        }
        
        return slopes;
    }
    
}

int main()
{
    

    std::string text = "My name is Mario.";
    std::vector<int> tok_ids;
    
    for (char c: text){
        tok_ids.push_back((int)c);
    }
    
    
    int vocab_size = 128; // since we are using ASCII we can just use 2^7 as our vocab_size
    int embedding_dim = 8;
    
    std::vector<std::vector<float>> embedding_table(vocab_size, std::vector<float>(embedding_dim));
    
    for(int i = 0; i<vocab_size; i++){
        for(int j = 0; j<embedding_dim; j++){
            embedding_table[i][j] = ((float) rand() / RAND_MAX)*2 - 1;
        }
    }
    
    std::vector<std::vector<float>> X;
    
    for(int id: tok_ids){
        X.push_back(embedding_table[id]);
    }
    
    for(const auto& vec: X){
        for(float val: vec){
            std::cout<<val<<" ";
        }
        std::cout << std::endl;
    }
    
    int m = X.size();
    int n = X[0].size();
    
    std::cout<<"Shape of X: ("<<m<<", "<<n<<")"<<std::endl;
    // X.unsqueeze(0)
    std::vector<std::vector<std::vector<float>>> X_unsqueezed;
    X_unsqueezed.push_back(X);
    
    m = X_unsqueezed.size();
    std::cout<<"batch_size: "<<m<<std::endl;
    
    
    
    int batch_size = 1;
    int seq_len = 17;
    int n_heads = 2;
    int d_head = ((int)embedding_dim / n_heads);
    
    std::vector<std::vector<float>> w_q(embedding_dim, std::vector<float>(embedding_dim));
    std::vector<std::vector<float>> w_k(embedding_dim, std::vector<float>(embedding_dim));
    std::vector<std::vector<float>> w_v(embedding_dim, std::vector<float>(embedding_dim));
    
    for(int i = 0; i<embedding_dim; i++){
        for(int j = 0; j<embedding_dim; j++){
            w_q[i][j] = ((float) rand() / RAND_MAX)*2 - 1;
            w_k[i][j] = ((float) rand() / RAND_MAX)*2 - 1;
            w_v[i][j] = ((float) rand() / RAND_MAX)*2 - 1;
            
        }
    }
    
    //Q, K, V matrices and scores
    
    auto Q = matmul(X_unsqueezed, w_q);
    auto K = matmul(X_unsqueezed, w_k);
    auto V = matmul(X_unsqueezed, w_v);
    
    auto Qh = reshape_heads(Q, batch_size, seq_len, n_heads, d_head);
    auto Kh = reshape_heads(K, batch_size, seq_len, n_heads, d_head);
    auto Vh = reshape_heads(V, batch_size, seq_len, n_heads, d_head);
    
    auto attn_scores = compute_attention_scores(Qh, Kh, batch_size, n_heads, seq_len, d_head);
    m = attn_scores.size();
    n = attn_scores[0].size();
    int o = attn_scores[0][0].size();
    int p = attn_scores[0][0][0].size();
    
    std::cout<<"1st dim:"<<m<<std::endl;
    std::cout<<"2nd dim:"<<n<<std::endl;
    std::cout<<"3rd dim:"<<o<<std::endl;
    std::cout<<"4th dim:"<<p<<std::endl;
    
    // rel_pos
    std::vector<float> slopes;
    
    slopes = get_slopes(n_heads);
    
    for(int i = 0; i<slopes.size(); i++){
        std::cout<<"Slope "<<i+1<<": "<<slopes[i]<<std::endl;
    }
    
    std::vector<std::vector<float>> rel_pos(seq_len, std::vector<float>(seq_len));
    
    for(int i= 0 ; i<seq_len; i++){
        for(int j = 0; j<seq_len; j++){
            rel_pos[i][j] = (float)(j-i);
            std::cout<<"->"<<rel_pos[i][j];
        }
        std::cout<<std::endl;
    }
    
    std::vector<std::vector<std::vector<float>>> rel_pos_unsqueezed;
    
    rel_pos_unsqueezed.push_back(rel_pos);
    
    m = rel_pos_unsqueezed.size();
    
    n = rel_pos_unsqueezed[0].size();
    
    o = rel_pos_unsqueezed[0][0].size();
    
    std::cout<<"Dimension 1 of unsqueezed rel_pos:"<<m<<std::endl;
    std::cout<<"Dimension 2 of unsqueezed rel_pos:"<<n<<std::endl;
    std::cout<<"Dimension 3 of unsqueezed rel_pos:"<<o<<std::endl;
    
    
    auto bias = alibi_bias(n_heads, seq_len, slopes, rel_pos);
    
    std::vector<std::vector<std::vector<std::vector<float>>>> alibi_bias;
    
    alibi_bias.push_back(bias);
    m = alibi_bias.size();
    
    n = alibi_bias[0].size();
    
    o = alibi_bias[0][0].size();
    
    p = alibi_bias[0][0][0].size();
    
    std::cout<<"Dimension 1 of unsqueezed alibi_bias:"<<m<<std::endl;
    std::cout<<"Dimension 2 of unsqueezed alibi_bias:"<<n<<std::endl;
    std::cout<<"Dimension 3 of unsqueezed alibi_bias:"<<o<<std::endl;
    std::cout<<"Dimension 4 of unsqueezed alibi_bias:"<<p<<std::endl;
    
    for(int i = 0; i<m; i++){
        for(int j = 0; j<n; j++){
            for(int k = 0; k<o; k++){
                for(int l = 0; l<p; l++){
                    attn_scores[i][j][k][l] += alibi_bias[i][j][k][l];
                    std::cout<<attn_scores[i][j][k][l]<<" ";
                }
                std::cout<<std::endl;
            }
        }
    }
    
    
    
    
    return 0;
    
}