"""
CSC737-001  : Project
Author      : Anh Doan
Instructor  : Mukulika Ghosh
"""

import matplotlib.pyplot as plt
import time
import gym
import cv2
import tensorflow as tf
import numpy as np
import random
import os
from collections import deque
from keras.models import Sequential, clone_model
from keras.layers import Dense, Flatten, Conv2D, Input
from keras.optimizers import Adam
from collections import deque

#Crop the image to remove all unnecessary are like point and white box.
def crop_image(image_frame):
    image_frame = image_frame[30:-12,5:-4]
    image_frame = np.average(image_frame,axis = 2)
    image_frame = cv2.resize(image_frame,(84,84),interpolation = cv2.INTER_NEAREST)
    image_frame = np.array(image_frame,dtype = np.uint8)
    return image_frame

#agent_memory used to skip the step when agent relize the ball is moving exactly same with episode in the past during the train (Save time) 
class agent_memory():
    def __init__(self,len_max):
        self.len_max = len_max
        self.frames = deque(maxlen = len_max)
        self.actions = deque(maxlen = len_max)
        self.rewards = deque(maxlen = len_max)
        self.done_flags = deque(maxlen = len_max)

    def add_exp_to_memory(self,next_frame, next_reward, next_action, next_terminal):
        self.frames.append(next_frame)
        self.actions.append(next_action)
        self.rewards.append(next_reward)
        self.done_flags.append(next_terminal)

#Starting a new round to 21 point with new ai(dummy), So the Ai training will get new experience
def new_round(name_env_pong, env, agent):
    env.reset()
    starting_frame = crop_image(env.step(0)[0])
    dummy_action = 0
    dummy_reward = 0
    dummy_done = False
    for i in range(3):
        agent.agent_memory.add_exp_to_memory(starting_frame, dummy_reward, dummy_action, dummy_done)

#Call the gym function. 
def make_env(name_env_pong, agent):
    env = gym.make(name_env_pong,render_mode='human')
    return env

#Agent step every state of the training process 
def agent_step(name_env_pong, env, agent, score, debug):
    
    #Save weights after every 100000 steps 
    agent.total_timesteps += 1
    if agent.total_timesteps % 100000 == 0:
      agent.model.save_weights('recent_weights.hdf5')
      print('\nWeights saved!')

    #Using trained data to decide add step to memory 
    next_frame, next_reward, next_terminal, info = env.step(agent.agent_memory.actions[-1])
    
    #Moving to next training and report the decision add step to memory
    next_frame = crop_image(next_frame)
    new_state = [agent.agent_memory.frames[-3], agent.agent_memory.frames[-2], agent.agent_memory.frames[-1], next_frame]
    new_state = np.moveaxis(new_state,0,2)/255 
    next_action = agent.get_action(new_state)

    #Return score after game ended then add the experience to memory of the agent
    if next_terminal:
        agent.agent_memory.add_exp_to_memory(next_frame, next_reward, next_action, next_terminal)
        return (score + next_reward),True
    agent.agent_memory.add_exp_to_memory(next_frame, next_reward, next_action, next_terminal)

    #Make the agent learn from memory if the data is satisfy 
    if len(agent.agent_memory.frames) > agent.starting_mem_len:
        agent.learn(debug)

    #This is for debug the game environment 
    if debug:
        env.render(mode='rgb_array')

    return (score + next_reward),False
    
#Starting new episode, train, then return the score
def starting_new_episode(name_env_pong, env, agent, debug = False):
    new_round(name_env_pong, env, agent)
    done = False
    score = 0
    while True:
        score,done = agent_step(name_env_pong,env,agent,score, debug)
        if done:
            break
    return score

#Agent class for Agent behavior. 
class Agent():
    def __init__(self,possible_actions,starting_mem_len,max_mem_len,default_epsilon,learn_rate, starting_lives = 5, debug = False):
        self.agent_memory = agent_memory(max_mem_len)
        self.possible_actions = possible_actions
        self.epsilon = default_epsilon
        self.epsilon_decay = .9/100000
        self.epsilon_min = .05
        self.gamma = .95
        self.learn_rate = learn_rate
        self.model = self._build_model()
        self.model_target = clone_model(self.model)
        self.total_timesteps = 0
        
        self.starting_mem_len = starting_mem_len
        self.learns = 0

    #CNN for agent
    def _build_model(self):
        model = Sequential()
        model.add(Input((84,84,4)))
        model.add(Conv2D(filters = 32,kernel_size = (8,8),strides = 4,data_format="channels_last", activation = 'relu',kernel_initializer = tf.keras.initializers.VarianceScaling(scale=2)))
        model.add(Conv2D(filters = 64,kernel_size = (4,4),strides = 2,data_format="channels_last", activation = 'relu',kernel_initializer = tf.keras.initializers.VarianceScaling(scale=2)))
        model.add(Conv2D(filters = 64,kernel_size = (3,3),strides = 1,data_format="channels_last", activation = 'relu',kernel_initializer = tf.keras.initializers.VarianceScaling(scale=2)))
        model.add(Flatten())
        model.add(Dense(512,activation = 'relu', kernel_initializer = tf.keras.initializers.VarianceScaling(scale=2)))
        model.add(Dense(len(self.possible_actions), activation = 'linear'))
        optimizer = Adam(self.learn_rate)
        model.compile(optimizer, loss=tf.keras.losses.Huber())
        model.summary()
        print('\nAgent Deployed\n')
        return model

    #Explore the and take action bas on epsilon. Get random number if bigger than default epsilon we have, then return max output
    def get_action(self,state):
        if np.random.rand() < self.epsilon:
            return random.sample(self.possible_actions,1)[0]
        a_index = np.argmax(self.model.predict(state))
        return self.possible_actions[a_index]

    #If the past 3 frames have the same in memory then terminate those. 
    def _index_valid(self,index):
        if self.agent_memory.done_flags[index-3] or self.agent_memory.done_flags[index-2] or self.agent_memory.done_flags[index-1] or self.agent_memory.done_flags[index]:
            return False
        else:
            return True

    #Learning behavior
    def learn(self,debug = False):
        #First we need 32 random state, next_states, actions_taken, next_rewards, and next_done_flags
        states = []
        next_states = []
        actions_taken = []
        next_rewards = []
        next_done_flags = []
        
        #Using the MSE(MEAN SQUARE ERROR) loss function
        while len(states) < 32:
            index = np.random.randint(4,len(self.agent_memory.frames) - 1)
            if self._index_valid(index):
                state = [self.agent_memory.frames[index-3], self.agent_memory.frames[index-2], self.agent_memory.frames[index-1], self.agent_memory.frames[index]]
                state = np.moveaxis(state,0,2)/255
                next_state = [self.agent_memory.frames[index-2], self.agent_memory.frames[index-1], self.agent_memory.frames[index], self.agent_memory.frames[index+1]]
                next_state = np.moveaxis(next_state,0,2)/255

                states.append(state)
                next_states.append(next_state)
                actions_taken.append(self.agent_memory.actions[index])
                next_rewards.append(self.agent_memory.rewards[index+1])
                next_done_flags.append(self.agent_memory.done_flags[index+1])

        #Ouputs from model, and the target model
        labels = self.model.predict(np.array(states))
        next_state_values = self.model_target.predict(np.array(next_states))
        
        #Labels and the output
        for i in range(32):
            action = self.possible_actions.index(actions_taken[i])
            labels[i][action] = next_rewards[i] + (not next_done_flags[i]) * self.gamma * max(next_state_values[i])

        #Train model based on the states and outputs
        self.model.fit(np.array(states),labels,batch_size = 32, epochs = 1, verbose = 0)
        if self.epsilon > self.epsilon_min:
            self.epsilon -= self.epsilon_decay
        self.learns += 1
        
        #Save model weight after 50000 step learned
        if self.learns % 50000 == 0:
            self.model_target.set_weights(self.model.get_weights())
            print('\nTarget model updated')

#Name of the environment on OpenAI Gym
name_env_pong = 'PongDeterministic-v4'

#Call agent class and environment to train
agent = Agent(possible_actions=[0,2,3],starting_mem_len=50000,max_mem_len=750000,default_epsilon = 1, learn_rate = .00025)
env = make_env(name_env_pong,agent)

last_50_avg = [-21]
scores = deque(maxlen = 50)
max_score = -21

# # To test the trained model uncomment these line below
# agent.model.load_weights('recent_weights.hdf5')
# agent.model_target.load_weights('recent_weights.hdf5')
# agent.epsilon = 1

env.reset()

#Create a folder to save plot
plots_dir = "plots"
os.makedirs(plots_dir, exist_ok=True)

#Training loop. Plot after every 50 episodes. 
for i in range(50000):
    step_count = agent.total_timesteps
    timee = time.time()
    score = starting_new_episode(name_env_pong, env, agent) 
    scores.append(score)
    if score > max_score:
        max_score = score

    print('\nEpisode: ' + str(i))
    print('Steps taken: ' + str(agent.total_timesteps - step_count))
    print('Time Taken: ' + str(time.time() - timee))
    print('Score: ' + str(score))
    print('Max Score: ' + str(max_score))
    print('Epsilon: ' + str(agent.epsilon))

    #Plot and save plot every 50 episode in file named plots
    if i%50==0 and i!=0:
        last_50_avg.append(sum(scores)/len(scores))
        plt.plot(np.arange(0,i+1,50),last_50_avg)
        plt.xlabel("Episode")
        plt.ylabel("Average Score")
        plt.grid(True)
        plot_filename = f"{plots_dir}/plot_episode_{i}.png"
        plt.savefig(plot_filename)
        #Close plot to save memory
        plt.close()
        print(f"Saved plot to {plot_filename}")