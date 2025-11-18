# -*- coding: utf-8 -*-
import os
import tensorflow as tf
from skimage.transform import resize
import random
import numpy as np
import matplotlib.pyplot as plt
from collections import deque # used for replay memory
from tf_networks import create_CNN
from tensorboardX import SummaryWriter
import robot_simulation as robot

# select mode
TRAIN = False
PLOT = True

# training environment parameters
ACTIONS = 50  # number of valid actions
GAMMA = 0.99  # decay rate of past observations
OBSERVE = 1e4  # timesteps to observe before training, 10000, waiting for filling up min replay samples, then start training
EXPLORE = 2e6  # frames over which to anneal epsilon # 2000000, for Dropout rate annealing
REPLAY_MEMORY = 10000  # number of previous transitions to remember
BATCH = 64  # size of minibatch
FINAL_RATE = 0  # final value of dropout rate
INITIAL_RATE = 0.9  # initial value of dropout rate
TARGET_UPDATE = 25000  # update frequency of the target network

network_dir = "../saved_networks/" + "cnn_" + str(ACTIONS)
if not os.path.exists(network_dir):
    os.makedirs(network_dir)
if TRAIN:
    log_dir = "../log/" + "cnn_" + str(ACTIONS)
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

'''
tf.compat.v1.trainable_variables() 是一个函数调用。
    compat： 这是 tf 模块中的一个子模块，全称是 "compatibility"（兼容性）。
    .v1： 这是 compat 模块中的一个子模块，专门用于存放 TensorFlow 1.x 版本的 API。
    .trainable_variables： 这是 tf.v1 模块中的一个函数。它的作用是返回一个列表，这个列表包含了当前计算图中所有被标记为“可训练”的变量。
'''
def copy_weights(sess):
    trainable = tf.compat.v1.trainable_variables()
    for i in range(len(trainable)//2):
        # 创建赋值操作
        assign_op = trainable[i+len(trainable)//2].assign(trainable[i]) # 可训练的参数中，前半部分是主网络的参数，后半部分是目标网络的参数，这里是把主网络的参数赋值给目标网络
        # 执行赋值操作
        sess.run(assign_op)

'''
流程
1. 配置 TensorFlow 会话 sess，设置 GPU 内存按需增长。
2. 创建主 Q 网络和目标 Q 网络，初始化了网络参数
3. 定义动作占位符和目标Q网络输出占位符
4. 定义选择动作的 Q 值计算操作
4. 定义损失函数和优化器（训练操作）
5. 初始化机器人训练环境，并得到初始状态

6. 将初始状态输入网络，得到初始 Q 值，即每一个动作的 Q 值
7. 选择Q值最大的动作，执行该动作，观察下一个状态和奖励
8. 将状态转换存储到经验回放缓冲区
9. 如果超过观察期，开始训练：
10.每隔 TARGET_UPDATE 步，将主网络权重复制到目标网络
11.从经验回放缓冲区随机采样一个 minibatch
12.计算 TD target
13.主网络输出值与 TD target 计算损失，执行梯度下降更新主网络参数
14.判断是否需要重定位机器人，是否任务完成，是否终止当前回合
15.更新状态为下一个状态，重复步骤 6-15 直到训练结束（因为这个代码是边采样边训练，一直更新训练用的replay buffer）
'''
def start():
    config = tf.compat.v1.ConfigProto() # 创建 TensorFlow 会话配置对象 ConfigProto()，用于设置会话行为（例如 GPU 配置）。
    config.gpu_options.allow_growth = True # 设置 GPU 内存按需增长（而不是一次占满全部显存），这在多程序运行或显存有限时很有用。
    '''
    会话是 TensorFlow 执行操作的运行环境，它负责：
        分配计算资源（CPU、GPU）
        保存变量的当前值
        执行计算图中的操作
        必须初始化：变量在使用前必须初始化
        所有TF的操作必须在会话中进行
    '''
    sess = tf.compat.v1.InteractiveSession(config=config) # 创建 TF 的会话，并应用上面的配置 Config
    s, readout, keep_rate = create_CNN(ACTIONS) # Q net  输入 状态 s，输出 readout（每个动作的 Q 值），keep_rate 用于 dropout
    s_target, readout_target, keep_rate_target = create_CNN(ACTIONS) # target Q net

    # define the cost function
    '''
    占位符就是一个变量的“空壳”，在定义计算图时使用，实际值在运行时通过 feed_dict 提供。
    数据来源等待外部输入。变量在计算图中存储数据，数据来源于计算图内部的操作。
    每次运行是占位符可以不一样的数据。变量需要assign赋值操作来改变数据。
    生命周期，占位符单次运行有效，变量会话期间一直存在。
    占位符用于输入数据，变量用于存储和更新模型参数。
    占位符不需要初始化，变量需要初始化。
    '''
    a = tf.compat.v1.placeholder("float", [None, ACTIONS]) # 动作占位符，形状为 [None, ACTIONS]，None 表示批量大小可变 a: 动作的one-hot编码
    y = tf.compat.v1.placeholder("float", [None]) # 目标 Q 值占位符，形状为 [None]，对应每个样本的目标 Q 值
    readout_action = tf.compat.v1.reduce_sum( # 形状为 [None]， 每个样本下选择的动作的 Q 值
        tf.multiply(readout, a), reduction_indices=1) # 计算所选动作的 Q 值，先将 readout 和 a 按元素相乘，再沿着动作维度求和，得到所选动作的 Q 值
    cost = tf.compat.v1.reduce_mean(tf.square(y - readout_action)) # 均方误差损失函数，计算目标 Q 值 y 和预测 Q 值 readout_action 之间的均方误差
    train_step = tf.compat.v1.train.AdamOptimizer(1e-5).minimize(cost) # 使用 Adam 优化器最小化损失函数，学习率为 1e-5， 训练步骤（操作）

    # initialize an training environment
    robot_explo = robot.Robot(0, TRAIN, PLOT)
    step_t = 0
    drop_rate = INITIAL_RATE
    total_reward = np.empty([0, 0])
    finish_all_map = False

    # store the previous observations in replay memory
    D = deque() # 双端队列，用于存储经验回放的过往状态转换 (s, a, r, s', terminal) replay buffer

    # tensorboard
    if TRAIN:
        writer = SummaryWriter(log_dir=log_dir)

    # saving and loading networks
    saver = tf.compat.v1.train.Saver() # 用于保存和恢复模型变量（权重）。
    '''
    下面这句话怎么和全局变量，即网络参数联系起来了呢？
    TF 会创建一个默认全局计算图，自动跟踪所有创建的变量。当调用 tf.compat.v1.train.Saver() 时，它会自动收集当前计算图中的所有可训练变量（即网络参数）。
    在create_CNN函数中定义的所有变量（权重和偏置）都会被添加到默认计算图中。因此，当创建 Saver 对象时，它会包含这些变量。
    全局默认图: TensorFlow 有一个全局默认计算图，所有导入的模块共享
    自动注册: tf.Variable() 和 tf.Operation 自动注册到当前默认图
    会话绑定: 会话与一个计算图绑定，默认会话使用默认图
    跨文件透明: 无论在哪文件，只要导入 TensorFlow，都操作同一个默认图
    '''
    sess.run(tf.compat.v1.global_variables_initializer()) # 初始化所有 TensorFlow 变量（主网络和目标网络的变量都会被初始化）。
    copy_weights(sess)
    if not TRAIN:
        checkpoint = tf.train.get_checkpoint_state(network_dir)
        if checkpoint and checkpoint.model_checkpoint_path:
            saver.restore(sess, checkpoint.model_checkpoint_path)
            print("Successfully loaded:", checkpoint.model_checkpoint_path)
        else:
            print("Could not find old network weights")

    # get the first state by doing nothing and preprocess the image to 80x80x1
    x_t = robot_explo.begin() # 标记着机器人位置的初始局部范围的图像
    x_t = resize(x_t, (84, 84)) # 调整图像大小为 84x84, 是缩放，不是裁剪
    s_t = np.reshape(x_t, (1, 84, 84, 1)) # reshape成 (1, 84, 84, 1) 的张量，1个样本，84x84大小，1个通道（灰度图）
    a_t_coll = [] # 用于存储因碰撞而避免的动作索引列表

    while TRAIN and step_t <= EXPLORE: # step_t 回合数
        # scale down dropout rate
        if drop_rate > FINAL_RATE and step_t > OBSERVE:
            drop_rate -= (INITIAL_RATE - FINAL_RATE) / EXPLORE # 线性衰减 dropout rate，从 INITIAL_RATE 衰减到 FINAL_RATE，随着训练进行，dropout 率逐渐降低

        # choose an action by uncertainty
        readout_t = readout.eval(feed_dict={s: s_t, keep_rate: 1-drop_rate})[0] # 前向传播，得到当前状态 s_t 下每个动作的 Q 值，应用 dropout
        readout_t[a_t_coll] = None # 避免选择之前碰撞过的动作(a_t_coll 收集了会碰撞动作的索引)，将这些动作的 Q 值设为 None
        a_t = np.zeros([ACTIONS]) # 初始化动作向量 a_t，形状为 [ACTIONS]，全为 0
        action_index = np.nanargmax(readout_t) # 选择 Q 值最大的动作索引，忽略 None 值
        a_t[action_index] = 1 # 将选择的动作索引位置设为 1，形成 one-hot 编码

        # run the selected action and observe next state and reward
        x_t1, r_t, terminal, complete, re_locate, collision_index, _ = robot_explo.step(action_index) # 执行动作，观察下一个状态 x_t1，奖励 r_t，是否终止 terminal 等信息
        x_t1 = resize(x_t1, (84, 84))
        x_t1 = np.reshape(x_t1, (1, 84, 84, 1))
        s_t1 = x_t1
        finish = terminal # 得到执行 at 之后的观测数据集合

        # store the transition
        D.append((s_t, a_t, r_t, s_t1, terminal))
        if len(D) > REPLAY_MEMORY:
            D.popleft()

        if step_t > OBSERVE:
            # update target network
            if step_t % TARGET_UPDATE == 0:
                copy_weights(sess) # 每隔 TARGET_UPDATE 步，将主网络的权重复制到目标网络

            # sample a minibatch to train on
            minibatch = np.array(random.sample(D, BATCH)) # 从经验回放缓冲区 D 中随机采样一个 minibatch，大小为 BATCH，存储为 numpy 数组

            # get the batch variables 拆分 minibatch 中的各个组成（s_j, a_j, r_j, s_j1）。minibatch维度为 (BATCH, 5)
            s_j_batch = np.vstack(minibatch[:, 0]) # 选取 minibatch 中的第 0 列（s_j），并垂直堆叠成一个批量张量，形状为 (BATCH, 84, 84, 1)
            a_batch = np.vstack(minibatch[:, 1])
            r_batch = np.vstack(minibatch[:, 2]).flatten() # 奖励 r_j，展平为一维数组，形状为 (BATCH,)
            s_j1_batch = np.vstack(minibatch[:, 3]) 

            readout_j1_batch = readout_target.eval(feed_dict={s_target: s_j1_batch, keep_rate_target: 1}) # 使用目标网络计算下一个状态 s_j1_batch 的 Q 值，应用 dropout
            end_multiplier = -(np.vstack(minibatch[:, 4]).flatten() - 1) # 这会将 terminal 为 True/1 映射为 0（因为 -(1-1)=0），terminal 为 False/0 映射为 1（-(0-1)=1）。用途是当终止时取消 gamma * max(Q') 项。
            '''
            注意：这里使用 np.max(readout_j1_batch) 而不是对每个样本分别取 np.max(readout_j1_batch, axis=1) —— 
            这看起来是个 bug/笔误，会用整个批次的全局最大值而不是每个样本的最大值。作者本意应是 np.max(readout_j1_batch, axis=1)。
            但按代码，np.max(readout_j1_batch) 返回单个标量，会广播到批量大小。
            没有使用双Q学习，仅用目标网络计算 max(Q')。
            '''
            y_batch = r_batch + GAMMA * np.max(readout_j1_batch) * end_multiplier # TD target 计算目标 Q 值 y_j，根据贝尔曼方程，考虑终止状态

            # perform gradient step
            '''
            1. 为什么 train_step.run() 必须输入 a_batch?
            因为损失函数 cost 需要用到 readout_action = Σ(readout * a)，而这一步必须知道 a 才能从 Q(s,·) 中选出 Q(s,a)。
            也就是：a_batch (a) = one-hot 动作，告诉网络：这一条样本中，被执行的动作是哪一个, 从而得到 Q(s,a)。
            2. 为什么需要输出 s_j_batch?
            因为loss 中需要 Q(s,a)啊，你没有直接输入Q(s,a),而是输入状态 s，通过前向传播计算 Q(s,·)，再结合 a 选出 Q(s,a)。

            你可以这样理解DQN
            训练时神经网络是在学习：
            “在这个 state（s_j）下，这个 action（a_j）的 Q 值应该是多少。”

            3. 为什么 keep_rate 是 0.2， 这里固定不变？
            因为训练时使用 dropout 来防止过拟合经验回放样本，增加鲁棒性，keep_rate=0.2 意味着每次前向传播时，有 80% 的神经元会被随机丢弃，只保留 20%。
            而前面进行主网络的动作选择时，keep_rate 是动态调整的，是为了在训练初期使用较高的 dropout 率，随着训练进行逐渐降低 dropout 率。
            这是为了在训练初期增加探索性，防止过拟合，随着训练进行，模型变得更稳定时，降低 dropout 率以利用更多信息。平衡探索与利用。
            '''
            train_step.run(feed_dict={
                y: y_batch,
                a: a_batch,
                s: s_j_batch,
                keep_rate: 0.2}
            )

            # update tensorboard
            new_average_reward = np.average(total_reward[len(total_reward) - 10000:]) # 计算最近 10000 步的平均奖励
            writer.add_scalar('average reward', new_average_reward, step_t) # 将平均奖励写入 TensorBoard，便于可视化训练过程

        step_t += 1 # 回合数增加
        total_reward = np.append(total_reward, r_t) # 记录这次的奖励到总奖励数组

        # save progress
        if step_t == 2e4 or step_t == 2e5 or step_t == 2e6:
            saver.save(sess, network_dir + '/cnn', global_step=step_t)

        print("TIMESTEP", step_t, "/ DROPOUT", drop_rate, "/ ACTION", action_index, "/ REWARD", r_t, "/ Terminal", finish, "\n")

        # reset the environment
        if finish: # 当前回合被终止，可能是完成了任务，或者碰撞等
            if complete: # 任务完成了，重新开始一个新任务
                x_t = robot_explo.begin() # 在机器人类中会在任务完成后，地图索引值加1，开始下一个地图任务
            if re_locate: # 需要重新定位，可能是机器人迷路了，逃不出去了
                x_t, re_locate_complete, _ = robot_explo.rescuer() # 调用 rescuer 方法进行重新定位
                if re_locate_complete: # 重新定位成功，重新开始当前任务
                    x_t = robot_explo.begin()
            x_t = resize(x_t, (84, 84))
            s_t = np.reshape(x_t, (1, 84, 84, 1))
            a_t_coll = []
            continue

        s_t = s_t1
    # testing
    while not TRAIN and not finish_all_map:
        # choose an action by policy
        readout_t = readout.eval(feed_dict={s: s_t, keep_rate: 1})[0]
        readout_t[a_t_coll] = None
        a_t = np.zeros([ACTIONS])
        action_index = np.nanargmax(readout_t)
        a_t[action_index] = 1

        # run the selected action and observe next state and reward
        x_t1, r_t, terminal, complete, re_locate, collision_index, finish_all_map = robot_explo.step(action_index)
        x_t1 = resize(x_t1, (84, 84))
        x_t1 = np.reshape(x_t1, (1, 84, 84, 1))
        s_t1 = x_t1
        finish = terminal

        step_t += 1
        print("TIMESTEP", step_t, "/ ACTION", action_index, "/ REWARD", r_t,
              "/ Q_MAX %e" % np.max(readout_t), "/ Terminal", finish, "\n")

        if finish:
            a_t_coll = []
            if complete:
                x_t = robot_explo.begin()
            if re_locate:
                x_t, re_locate_complete, finish_all_map = robot_explo.rescuer()
                if re_locate_complete:
                    x_t = robot_explo.begin()
            x_t = resize(x_t, (84, 84))
            s_t = np.reshape(x_t, (1, 84, 84, 1))
            continue

        # avoid collision next time
        if collision_index:
            a_t_coll.append(action_index)
            continue
        a_t_coll = []
        s_t = s_t1


if __name__ == "__main__":
    start()
    if PLOT:
        plt.show()
