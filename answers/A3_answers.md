### question A3.2. (neural networks)
***please note that this is just a rough draft write-up of my results and answers for question A3. The final answers, formatted properly in LaTEX, is in the final report write-up.***

# part A3.2.a. 
diff between ALS and neural networks (autoencoder)

1. linear vs. nonlinear
   ALS predicts a rating using a simple dot product of two learned vectors (a user vector and an item vector). this is a linear operation. the autoencoder passes the input through two sigmoid functions, so it can learn curved, nonlinear relationships between questions instead of just a straight-line combination.

2. how training works
   ALS trains by alternating: fix the item vectors and solve for the user vectors, then fix the user vectors and solve for the item vectors, back and forth. the autoencoder trains all its weights (both layers) at the same time, in one process, using backpropagation and gradient descent.

3. what is actually learned
   ALS learns a separate fixed vector for every single student. that vector only means something for students who were already in the training data. the autoencoder instead learns one shared function (the two weight matrices) that takes any student's answer vector as input and produces a prediction, so it can be applied to a brand new student it has never seen before, as long as you have some of their answers.

4. how the model size scales
   in ALS, the number of parameters grows with both the number of students and the number of questions, since every student and every question gets its own vector. in the autoencoder, the number of parameters only depends on the number of questions and the chosen bottleneck size k, not on how many students are in the dataset.


# part A3.2.c.

## step 1, tuning optimization hyperparameters such as lr and # iterations.

### here we fix k = 50 and test out different lr

*RUN 1:*
Epoch: 0        Training Cost: 14399.990870      Valid Acc: 0.5167936776742873
Epoch: 1        Training Cost: 14172.178895      Valid Acc: 0.532317245272368
Epoch: 2        Training Cost: 13976.599756      Valid Acc: 0.5443127293254304
Epoch: 3        Training Cost: 13800.461469      Valid Acc: 0.5567315834038951
Epoch: 4        Training Cost: 13636.571722      Valid Acc: 0.5681625740897545
Epoch: 5        Training Cost: 13481.484046      Valid Acc: 0.5770533446232007
Epoch: 6        Training Cost: 13334.213036      Valid Acc: 0.5879198419418572
Epoch: 7        Training Cost: 13195.229768      Valid Acc: 0.5956816257408976
Epoch: 8        Training Cost: 13065.636365      Valid Acc: 0.6027377928309342
Epoch: 9        Training Cost: 12946.543063      Valid Acc: 0.6073948631103585
Epoch: 10       Training Cost: 12838.682128      Valid Acc: 0.6110640699971776
Epoch: 11       Training Cost: 12742.253435      Valid Acc: 0.6144510302003952
Epoch: 12       Training Cost: 12656.946682      Valid Acc: 0.6158622636184025
Epoch: 13       Training Cost: 12582.060046      Valid Acc: 0.6179791137454135
Epoch: 14       Training Cost: 12516.647704      Valid Acc: 0.6205193338978267
lr=0.001,num_epoch=15, lamb=0.0
k = 50: accuracy = 0.6205193338978267
50

*Run 2* lr = 0.1
Epoch: 0        Training Cost: 13834.500329      Valid Acc: 0.6052780129833475
Epoch: 1        Training Cost: 12794.731858      Valid Acc: 0.6196725938470223
Epoch: 2        Training Cost: 12424.074618      Valid Acc: 0.6247530341518487
Epoch: 3        Training Cost: 12257.121542      Valid Acc: 0.6268698842788597
Epoch: 4        Training Cost: 12120.303869      Valid Acc: 0.6291278577476714
Epoch: 5        Training Cost: 11986.494671      Valid Acc: 0.630962461191081
Epoch: 6        Training Cost: 11851.100913      Valid Acc: 0.6344905447360993
Epoch: 7        Training Cost: 11712.066555      Valid Acc: 0.6375952582557155
Epoch: 8        Training Cost: 11568.343036      Valid Acc: 0.6432401919277448
Epoch: 9        Training Cost: 11419.902334      Valid Acc: 0.6471916454981654
Epoch: 10       Training Cost: 11267.600858      Valid Acc: 0.6507197290431838
Epoch: 11       Training Cost: 11112.853535      Valid Acc: 0.6546711826136042
Epoch: 12       Training Cost: 10957.287709      Valid Acc: 0.6589048828676263
Epoch: 13       Training Cost: 10802.473397      Valid Acc: 0.6610217329946373
Epoch: 14       Training Cost: 10649.750377      Valid Acc: 0.66539655659046
lr=0.01,num_epoch=15, lamb=0.0
k = 50: accuracy = 0.66539655659046
50

*run 3* lr=0.05
Epoch: 0        Training Cost: 13358.619210      Valid Acc: 0.627293254304262
Epoch: 1        Training Cost: 12291.808356      Valid Acc: 0.6392887383573242
Epoch: 2        Training Cost: 11583.857609      Valid Acc: 0.6549534292972058
Epoch: 3        Training Cost: 10910.647501      Valid Acc: 0.6652554332486593
Epoch: 4        Training Cost: 10288.617252      Valid Acc: 0.6699125035280835
Epoch: 5        Training Cost: 9731.308529       Valid Acc: 0.6741462037821055
Epoch: 6        Training Cost: 9217.102665       Valid Acc: 0.6772509173017217
Epoch: 7        Training Cost: 8730.706149       Valid Acc: 0.6795088907705334
Epoch: 8        Training Cost: 8265.748294       Valid Acc: 0.6814846175557437
Epoch: 9        Training Cost: 7820.792388       Valid Acc: 0.6802145074795372
Epoch: 10       Training Cost: 7396.683945       Valid Acc: 0.6795088907705334
Epoch: 11       Training Cost: 6994.994153       Valid Acc: 0.68077900084674
Epoch: 12       Training Cost: 6616.118689       Valid Acc: 0.6790855207451313
Epoch: 13       Training Cost: 6259.541138       Valid Acc: 0.6785210273779283
Epoch: 14       Training Cost: 5924.312797       Valid Acc: 0.6779565340107254
***lr=0.05,num_epoch=15, lamb=0.0***
k = 50: accuracy = 0.6779565340107254
50

*run 4* lr = 0.1
Epoch: 0        Training Cost: 13343.133066      Valid Acc: 0.6339260513688965
Epoch: 1        Training Cost: 11934.849679      Valid Acc: 0.6508608523849845
Epoch: 2        Training Cost: 10918.627764      Valid Acc: 0.6662432966412645
Epoch: 3        Training Cost: 10000.525431      Valid Acc: 0.6747106971493085
Epoch: 4        Training Cost: 9144.199328       Valid Acc: 0.6779565340107254
Epoch: 5        Training Cost: 8317.939142       Valid Acc: 0.6768275472763196
Epoch: 6        Training Cost: 7533.085791       Valid Acc: 0.6754163138583121
Epoch: 7        Training Cost: 6807.012926       Valid Acc: 0.6761219305673158
Epoch: 8        Training Cost: 6145.660189       Valid Acc: 0.6725938470222975
Epoch: 9        Training Cost: 5549.564597       Valid Acc: 0.6704769968952865
Epoch: 10       Training Cost: 5019.442927       Valid Acc: 0.6707592435788879
Epoch: 11       Training Cost: 4548.464851       Valid Acc: 0.6687835167936776
Epoch: 12       Training Cost: 4132.763104       Valid Acc: 0.6670900366920689
Epoch: 13       Training Cost: 3755.788854       Valid Acc: 0.6668077900084673
Epoch: 14       Training Cost: 3425.077901       Valid Acc: 0.6661021732994638
lr=0.1,num_epoch=15, lamb=0.0
k = 50: accuracy = 0.6661021732994638
50

### therefore we pick lr = 0.05 and epochs = 8 with the highest accuracy.



## now for tuning k from [10,50,100,200,500], after choosing optimization hyperparameters:

Epoch: 0        Training Cost: 13862.232171      Valid Acc: 0.5975162291843071
Epoch: 1        Training Cost: 12728.208355      Valid Acc: 0.6241885407846458
Epoch: 2        Training Cost: 12120.594709      Valid Acc: 0.6388653683319221
Epoch: 3        Training Cost: 11710.570443      Valid Acc: 0.6474738921817669
Epoch: 4        Training Cost: 11354.302479      Valid Acc: 0.658058142816822
Epoch: 5        Training Cost: 11031.976203      Valid Acc: 0.6621507197290432
Epoch: 6        Training Cost: 10738.767975      Valid Acc: 0.6672311600338696
Epoch: 7        Training Cost: 10474.672917      Valid Acc: 0.6737228337567034
Epoch: 0        Training Cost: 13358.619210      Valid Acc: 0.627293254304262
Epoch: 1        Training Cost: 12291.808356      Valid Acc: 0.6392887383573242
Epoch: 2        Training Cost: 11583.857609      Valid Acc: 0.6549534292972058
Epoch: 3        Training Cost: 10910.647501      Valid Acc: 0.6652554332486593
Epoch: 4        Training Cost: 10288.617252      Valid Acc: 0.6699125035280835
Epoch: 5        Training Cost: 9731.308529       Valid Acc: 0.6741462037821055
Epoch: 6        Training Cost: 9217.102665       Valid Acc: 0.6772509173017217
Epoch: 7        Training Cost: 8730.706149       Valid Acc: 0.6795088907705334
Epoch: 0        Training Cost: 13446.729870      Valid Acc: 0.6255997742026531
Epoch: 1        Training Cost: 12392.957571      Valid Acc: 0.6418289585097375
Epoch: 2        Training Cost: 11603.776274      Valid Acc: 0.6562235393734124
Epoch: 3        Training Cost: 10863.035932      Valid Acc: 0.6641264465142535
Epoch: 4        Training Cost: 10170.551518      Valid Acc: 0.6755574372001129
Epoch: 5        Training Cost: 9509.007886       Valid Acc: 0.6804967541631386
Epoch: 6        Training Cost: 8859.462961       Valid Acc: 0.6804967541631386
Epoch: 7        Training Cost: 8213.958639       Valid Acc: 0.6809201241885408
Epoch: 0        Training Cost: 13804.265723      Valid Acc: 0.6158622636184025
Epoch: 1        Training Cost: 12683.906879      Valid Acc: 0.6343494213942986
Epoch: 2        Training Cost: 11825.251467      Valid Acc: 0.6473327688399662
Epoch: 3        Training Cost: 11069.781848      Valid Acc: 0.6581992661586227
Epoch: 4        Training Cost: 10354.470345      Valid Acc: 0.6672311600338696
Epoch: 5        Training Cost: 9634.101223       Valid Acc: 0.6713237369460909
Epoch: 6        Training Cost: 8878.480391       Valid Acc: 0.6730172170476997
Epoch: 7        Training Cost: 8092.261275       Valid Acc: 0.677109793959921
Epoch: 0        Training Cost: 14908.583156      Valid Acc: 0.6040079029071408
Epoch: 1        Training Cost: 13507.319561      Valid Acc: 0.624611910810048
Epoch: 2        Training Cost: 12510.077481      Valid Acc: 0.6335026813434942
Epoch: 3        Training Cost: 11722.762711      Valid Acc: 0.6481795088907706
Epoch: 4        Training Cost: 11019.424181      Valid Acc: 0.6535421958791984
Epoch: 5        Training Cost: 10332.281991      Valid Acc: 0.6577758961332204
Epoch: 6        Training Cost: 9600.619630       Valid Acc: 0.663279706463449
Epoch: 7        Training Cost: 8794.184896       Valid Acc: 0.6662432966412645

lr=0.05,num_epoch=8, lamb=0.0
k = 10: accuracy = 0.6737228337567034
k = 50: accuracy = 0.6795088907705334
k = 100: accuracy = 0.6809201241885408
k = 200: accuracy = 0.677109793959921
k = 500: accuracy = 0.6662432966412645
100

### therefore we pick k*=100.

# part A3.2.d.

***plot is saved as nn_objective_vs_epoch.png. ***

***k* = 100, test accuracy = 0.6805***

Training loss per epoch: ['13446.7', '12393.0', '11603.8', '10863.0', '10170.6', '9509.0', '8859.5', '8214.0']

Validation loss per epoch: ['1617.3', '1567.1', '1520.8', '1484.8', '1461.9', '1449.7', '1443.7', '1443.1']

***conclusion: raining loss decreases steadily throughout training. validation loss also decreases throughout but with sharply diminishing returns, nearly plateauing by the final epoch, indicating the model is approaching, but has not yet crossed into, overfitting at k=100 with 8 epochs. final test accuracy: 0.6805, closely matching validation accuracy (0.6809), confirming the validation set is a reliable proxy for generalization***

# part A3.2e.

output from run: 

Epoch: 0        Training Cost: 13446.525898      Valid Acc: 0.6253175275190517
Epoch: 1        Training Cost: 12417.970789      Valid Acc: 0.6409822184589331
Epoch: 2        Training Cost: 11668.414426      Valid Acc: 0.6528365791701948
Epoch: 3        Training Cost: 10978.742663      Valid Acc: 0.6639853231724527
Epoch: 4        Training Cost: 10348.265609      Valid Acc: 0.6731583403895004
Epoch: 5        Training Cost: 9759.874542       Valid Acc: 0.6795088907705334
Epoch: 6        Training Cost: 9193.108783       Valid Acc: 0.6817668642393452
Epoch: 7        Training Cost: 8636.075506       Valid Acc: 0.6800733841377364
lambda = 0.001: {'valid_acc': 0.6800733841377364, 'test_acc': 0.6830369743155518}
Epoch: 0        Training Cost: 13446.234609      Valid Acc: 0.6229184307084392
Epoch: 1        Training Cost: 12617.580781      Valid Acc: 0.6361840248377082
Epoch: 2        Training Cost: 12140.147173      Valid Acc: 0.6469093988145639
Epoch: 3        Training Cost: 11757.326386      Valid Acc: 0.6542478125882021
Epoch: 4        Training Cost: 11458.008726      Valid Acc: 0.659046006209427
Epoch: 5        Training Cost: 11227.772222      Valid Acc: 0.6631385831216483
Epoch: 6        Training Cost: 11048.374611      Valid Acc: 0.6648320632232572
Epoch: 7        Training Cost: 10903.815154      Valid Acc: 0.6677956534010725
lambda = 0.01: {'valid_acc': 0.6677956534010725, 'test_acc': 0.6731583403895004}
Epoch: 0        Training Cost: 13499.402151      Valid Acc: 0.6031611628563365
Epoch: 1        Training Cost: 13301.756935      Valid Acc: 0.6079593564775614
Epoch: 2        Training Cost: 13233.061015      Valid Acc: 0.6128986734405871
Epoch: 3        Training Cost: 13165.196826      Valid Acc: 0.6138865368331922
Epoch: 4        Training Cost: 13097.284597      Valid Acc: 0.619813717188823
Epoch: 5        Training Cost: 13028.060840      Valid Acc: 0.6210838272650296
Epoch: 6        Training Cost: 12957.290342      Valid Acc: 0.622495060683037
Epoch: 7        Training Cost: 12887.552711      Valid Acc: 0.6237651707592435
lambda = 0.1: {'valid_acc': 0.6237651707592435, 'test_acc': 0.6215071972904318}
Epoch: 0        Training Cost: 13724.191740      Valid Acc: 0.5999153259949196
Epoch: 1        Training Cost: 13410.562901      Valid Acc: 0.609793959920971
Epoch: 2        Training Cost: 13184.679698      Valid Acc: 0.6164267569856055
Epoch: 3        Training Cost: 13013.732551      Valid Acc: 0.6185436071126165
Epoch: 4        Training Cost: 12882.933476      Valid Acc: 0.6205193338978267
Epoch: 5        Training Cost: 12782.026178      Valid Acc: 0.6200959638724245
Epoch: 6        Training Cost: 12703.608333      Valid Acc: 0.6200959638724245
Epoch: 7        Training Cost: 12642.219634      Valid Acc: 0.6205193338978267
lambda = 1.0: {'valid_acc': 0.6205193338978267, 'test_acc': 0.6215071972904318}
***lambda star: 0.001, {'valid_acc': 0.6800733841377364, 'test_acc': 0.6830369743155518}***

### answer
no, it doesn't perform better with regularization penalty. Baseline from part (d), no penalty at all: val 0.6809, test 0.6805.
The pattern is monotonic and unambiguous, every increase in λ makes both validation and test accuracy worse. λ=0.001 (the weakest penalty tried) wins; λ=1.0 (the strongest) is worst of all, dropping accuracy by over 6 points from baseline. if regularization were fixing overfitting, you'd expect the opposite shape: accuracy rising as λ grows from 0, peaking somewhere in the middle, then falling once the penalty gets too aggressive. you don't see that peak at all, but the curve only goes down.