// the gate activations of ggml_gated_delta_net_deferred, rounded as in gated_delta_net_deferred.comp
float gdn_log_decay(float g, float dt, float a) {
    const float x = g + dt;
    precise float decay = ((x > 20.0) ? x : log(1.0 + exp(x))) * a;
    return decay;
}

float gdn_beta(float beta) {
    return 1.0 / (1.0 + exp(-beta));
}
