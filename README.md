# An Investigation on the Feasibility of Machine Learning Models in Predicting and Preventing Credential Stuffing Attacks

NB: See [demo](Men5ah/CAPSTONE/demo) for a demonstration of the system
For my full presentation, use this link: [Presentation](https://youtu.be/Q0IXb5xIzzY)

Account Takeover Attacks (ATOs), fueled in large part by credential stuffing, are increasing at an alarming pace, presenting dire risks to individuals and organizations. Legacy
security solutions are hard-pressed to match the escalating automation and innovation of credential stuffing attacks, especially with high-risk, low-tech users remaining exposed through
password re-use and security unawareness. Despite the promise of Machine Learning (ML) in cybersecurity, its potential in predicting and blocking credential stuffing, specifically for
this at-risk population, is unknown. The present research explores the performance of ML models in predicting and blocking credential stuffing attacks against high-risk, non-technical
users. A two-phased approach involved the generation of synthetic datasets simulating credential stuffing attempts with clean and noisy data. Behavioral and network features
were meticulously crafted to differentiate between human users and automated bots.

Machine learning sequences incorporating Recurrent Neural Networks (RNN), Long ShortTerm Memory (LSTM), and Convolutional LSTM (ConvLSTM) were established and experimented with. Although 
the models worked exceptionally well with clean data, their work with noisy data recorded approximately 80% accuracy, with the RNN being slightly better. Real-time deployment of the 
trained RNN model in the simulated environment caused severe degradation in its performance, achieving 52% accuracy with a bias towards labeling login attempts as attacks. The key 
findings are that ML models have modest effectiveness in this domain, with significant limitations in transitioning from controlled training to simulated real-world settings. Simulated 
data usage, class imbalance problems, and dynamic nature of actual attacks created limitations. Nonetheless, the research provides a proof-of-concept that machine learning-based user 
behavior profiling is a promising avenue for proactive security but requires strict validation, ongoing model updating, and robust real-world defenses in order to be feasible in practice.


Keywords – Account Takeover Attacks (ATOs), Credential Stuffing, Machine Learning (ML), Bot Detection, User Behavior Analysis (UBA), High-Risk Users, Predictive Modeling, RNN (Recurrent Neural Network), LSTM (Long Short-Term Memory), ConvLSTM
(Convolutional LSTM)
